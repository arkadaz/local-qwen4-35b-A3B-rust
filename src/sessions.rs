use crate::gpu::model::PrefixCheckpoint;
use std::collections::VecDeque;
use std::sync::Arc;

const MOST_PARKED_BYTES: usize = 8 << 30;
const PARKED_STATES: usize = 3;

#[derive(Clone)]
pub struct Session {
    live: Arc<PrefixCheckpoint>,
    states: Vec<Arc<PrefixCheckpoint>>,
}

impl Session {
    pub fn new<'a>(
        live: PrefixCheckpoint,
        states: impl Iterator<Item = &'a Arc<PrefixCheckpoint>>,
    ) -> Session {
        let mut states: Vec<Arc<PrefixCheckpoint>> = states
            .filter(|state| live.tokens.starts_with(&state.tokens))
            .cloned()
            .collect();
        states.sort_by_key(|state| std::cmp::Reverse(state.tokens.len()));
        states.truncate(PARKED_STATES);
        Session {
            live: Arc::new(live),
            states,
        }
    }

    pub fn from_checkpoints(checkpoints: Vec<PrefixCheckpoint>) -> Option<Session> {
        let mut checkpoints = checkpoints.into_iter().map(Arc::new);
        let live = checkpoints.next()?;
        Some(Session {
            live,
            states: checkpoints.collect(),
        })
    }

    pub fn checkpoints(&self) -> Vec<Arc<PrefixCheckpoint>> {
        std::iter::once(&self.live)
            .chain(&self.states)
            .cloned()
            .collect()
    }

    pub fn is_same(&self, other: &Session) -> bool {
        Arc::ptr_eq(&self.live, &other.live)
    }

    fn bytes(&self) -> usize {
        self.live.bytes() + self.states.iter().map(|state| state.bytes()).sum::<usize>()
    }
}

pub struct Start {
    pub state: Arc<PrefixCheckpoint>,
    pub kv: Option<Arc<PrefixCheckpoint>>,
}

#[derive(Default)]
pub struct Sessions {
    parked: VecDeque<Session>,
}

impl Sessions {
    pub fn park(&mut self, session: Session) {
        self.park_within(session, MOST_PARKED_BYTES);
    }

    fn park_within(&mut self, session: Session, most_bytes: usize) {
        self.parked.retain(|old| {
            let common = common_prefix_len(&old.live.tokens, &session.live.tokens);
            common * 4 < old.live.tokens.len() * 3
        });
        let mut bytes = session.bytes() + self.parked.iter().map(Session::bytes).sum::<usize>();
        while bytes > most_bytes {
            match self.parked.pop_front() {
                Some(oldest) => bytes -= oldest.bytes(),
                None => break,
            }
        }
        self.parked.push_back(session);
    }

    pub fn covering(&self, tokens: &[u32]) -> Option<&Session> {
        self.parked
            .iter()
            .find(|session| session.live.tokens.starts_with(tokens))
    }

    pub fn closest(&self, tokens: &[u32]) -> Option<&Arc<PrefixCheckpoint>> {
        self.parked
            .iter()
            .map(|session| &session.live)
            .max_by_key(|live| common_prefix_len(&live.tokens, tokens))
    }

    pub fn best_start<'a>(
        &'a self,
        others: impl Iterator<Item = &'a Arc<PrefixCheckpoint>>,
        ids: &[u32],
        live_common: usize,
    ) -> Option<Start> {
        let closest = self.closest(ids);
        let parked_common = closest.map_or(0, |live| common_prefix_len(&live.tokens, ids));
        let parked = self
            .parked
            .iter()
            .flat_map(|session| std::iter::once(&session.live).chain(&session.states));
        let mut best: Option<Start> = None;
        for state in parked.chain(others) {
            let length = state.tokens.len();
            let longest = best.as_ref().map_or(0, |start| start.state.tokens.len());
            if length <= longest || length >= ids.len() || !ids.starts_with(&state.tokens) {
                continue;
            }
            let kv = if live_common >= length {
                None
            } else if state.has_kv() {
                Some(Arc::clone(state))
            } else if parked_common >= length {
                closest.cloned()
            } else {
                continue;
            };
            best = Some(Start {
                state: Arc::clone(state),
                kv,
            });
        }
        best
    }
}

pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests {
    use super::{PARKED_STATES, Session, Sessions, common_prefix_len};
    use crate::gpu::model::PrefixCheckpoint;
    use std::sync::Arc;

    const KV_BYTES: usize = 100;

    fn state(tokens: &[u32]) -> Arc<PrefixCheckpoint> {
        Arc::new(PrefixCheckpoint::dummy_for_test(tokens.to_vec(), 0))
    }

    fn session(tokens: &[u32], states: &[Arc<PrefixCheckpoint>]) -> Session {
        let live = PrefixCheckpoint::dummy_for_test(tokens.to_vec(), KV_BYTES);
        Session::new(live, states.iter())
    }

    fn lengths(sessions: &Sessions) -> Vec<usize> {
        sessions
            .parked
            .iter()
            .map(|session| session.live.tokens.len())
            .collect()
    }

    #[test]
    fn a_session_keeps_its_longest_states_and_no_other_conversation() {
        let tokens: Vec<u32> = (0..50).collect();
        let states: Vec<_> = [10, 40, 20, 30]
            .map(|length| state(&tokens[..length]))
            .into_iter()
            .chain([state(&[7, 8, 9])])
            .collect();
        let session = session(&tokens, &states);
        let kept: Vec<usize> = session.states.iter().map(|s| s.tokens.len()).collect();
        assert_eq!(kept, [40, 30, 20]);
        assert_eq!(kept.len(), PARKED_STATES);
    }

    #[test]
    fn parking_replaces_the_same_conversation_and_drops_the_oldest_past_the_limit() {
        let a: Vec<u32> = (0..40).collect();
        let b: Vec<u32> = (100..130).collect();
        let c: Vec<u32> = (200..220).collect();
        let mut sessions = Sessions::default();
        sessions.park_within(session(&a[..30], &[]), 250);
        sessions.park_within(session(&b, &[]), 250);
        sessions.park_within(session(&a, &[]), 250);
        assert_eq!(lengths(&sessions), [30, 40], "a replaced its shorter self");
        sessions.park_within(session(&c, &[]), 250);
        assert_eq!(lengths(&sessions), [40, 20], "b was the oldest");
        sessions.park_within(session(&b, &[]), 50);
        assert_eq!(lengths(&sessions), [30], "one session always stays");
    }

    #[test]
    fn a_conversation_comes_back_from_its_parked_end_or_a_state_before_it() {
        let a: Vec<u32> = (0..60).collect();
        let states = [state(&a[..50])];
        let mut sessions = Sessions::default();
        sessions.park(session(&a, &states));
        let mut longer = a.clone();
        longer.extend([900, 901]);
        let start = sessions
            .best_start(std::iter::empty(), &longer, 0)
            .expect("the parked end fits");
        assert_eq!(start.state.tokens.len(), 60);
        assert!(start.kv.is_some_and(|kv| kv.tokens == a));

        let mut rewritten = a[..55].to_vec();
        rewritten.extend([900, 901]);
        let start = sessions
            .best_start(std::iter::empty(), &rewritten, 0)
            .expect("the state before the change fits");
        assert_eq!(start.state.tokens.len(), 50);
        assert!(start.kv.is_some_and(|kv| kv.tokens == a));
    }

    #[test]
    fn the_live_cache_is_not_copied_when_it_already_holds_the_tokens() {
        let a: Vec<u32> = (0..60).collect();
        let ring = [state(&a[..20]), state(&a[..40])];
        let sessions = Sessions::default();
        let start = sessions
            .best_start(ring.iter(), &a, 45)
            .expect("the live cache reaches the second state");
        assert_eq!(start.state.tokens.len(), 40);
        assert!(start.kv.is_none());
        let start = sessions
            .best_start(ring.iter(), &a, 25)
            .expect("the live cache reaches the first state");
        assert_eq!(start.state.tokens.len(), 20);
        assert!(sessions.best_start(ring.iter(), &a, 5).is_none());
        assert!(sessions.best_start(ring.iter(), &a[..20], 20).is_none());
    }

    #[test]
    fn covering_finds_a_session_that_already_holds_the_tokens() {
        let a: Vec<u32> = (0..60).collect();
        let mut sessions = Sessions::default();
        sessions.park(session(&a, &[]));
        assert!(sessions.covering(&a).is_some());
        assert!(sessions.covering(&a[..30]).is_some());
        let mut other = a[..30].to_vec();
        other.push(900);
        assert!(sessions.covering(&other).is_none());
        assert_eq!(common_prefix_len(&a, &other), 30);
    }
}
