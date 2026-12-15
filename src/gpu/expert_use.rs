use std::cmp::Reverse;

pub const USE_FILE: &str = "expert-use.txt";

#[derive(Debug, Clone, PartialEq)]
pub struct ExpertUse {
    pub layers: Vec<Vec<u32>>,
}

impl ExpertUse {
    pub fn parse(text: &str) -> Result<ExpertUse, String> {
        let mut layers = Vec::new();
        let mut failure = None;
        for (index, line) in text.lines().enumerate() {
            match line_counts(line, index + 1) {
                Ok(counts) => layers.push(counts),
                Err(reason) => {
                    failure = Some(reason);
                    break;
                }
            }
        }
        match failure {
            Some(reason) => Err(reason),
            None => Ok(ExpertUse { layers }),
        }
    }

    pub fn text(&self) -> String {
        let mut text = String::new();
        for counts in &self.layers {
            let words: Vec<String> = counts.iter().map(u32::to_string).collect();
            text.push_str(&words.join(" "));
            text.push('\n');
        }
        text
    }

    pub fn add(&mut self, other: &ExpertUse) {
        for (layer, other_layer) in self.layers.iter_mut().zip(&other.layers) {
            for (count, other_count) in layer.iter_mut().zip(other_layer) {
                *count += other_count;
            }
        }
    }
}

fn line_counts(line: &str, line_number: usize) -> Result<Vec<u32>, String> {
    let mut counts = Vec::new();
    for word in line.split_whitespace() {
        match word.parse::<u32>() {
            Ok(count) => counts.push(count),
            Err(_) => {
                return Err(format!(
                    "{USE_FILE} line {line_number}: \"{word}\" is not a whole number"
                ));
            }
        }
    }
    Ok(counts)
}

pub fn placing_order(
    uses: Option<&ExpertUse>,
    experts_in_layer: &[usize],
) -> Result<Vec<(usize, usize)>, String> {
    match uses {
        None => Ok(by_use(&no_picks(experts_in_layer))),
        Some(uses) => match shape_refusal(uses, experts_in_layer) {
            Some(reason) => Err(reason),
            None => Ok(by_use(uses)),
        },
    }
}

pub fn read_use(dir: &str) -> Result<Option<ExpertUse>, String> {
    let path = format!("{dir}/{USE_FILE}");
    match std::fs::read_to_string(&path) {
        Ok(text) => ExpertUse::parse(&text).map(Some),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("{USE_FILE}: {error}")),
    }
}

fn no_picks(experts_in_layer: &[usize]) -> ExpertUse {
    ExpertUse {
        layers: experts_in_layer
            .iter()
            .map(|experts| vec![0; *experts])
            .collect(),
    }
}

fn shape_refusal(uses: &ExpertUse, experts_in_layer: &[usize]) -> Option<String> {
    if uses.layers.len() != experts_in_layer.len() {
        return Some(format!(
            "{USE_FILE} has {} lines, the model has {} layers with experts",
            uses.layers.len(),
            experts_in_layer.len()
        ));
    }
    for (index, (counts, experts)) in uses.layers.iter().zip(experts_in_layer).enumerate() {
        if counts.len() != *experts {
            return Some(format!(
                "{USE_FILE} line {}: {} numbers, the layer has {experts} experts",
                index + 1,
                counts.len()
            ));
        }
    }
    None
}

fn by_use(uses: &ExpertUse) -> Vec<(usize, usize)> {
    let mut picks = Vec::new();
    for (layer, counts) in uses.layers.iter().enumerate() {
        for (number, count) in counts.iter().enumerate() {
            picks.push((*count, layer, number));
        }
    }
    picks.sort_by_key(|(count, layer, number)| (Reverse(*count), *layer, *number));
    picks
        .into_iter()
        .map(|(_, layer, number)| (layer, number))
        .collect()
}

pub fn share_in_vram(order: &[(usize, usize)], vram_experts: usize, held_out: &ExpertUse) -> f64 {
    let mut in_vram: u64 = 0;
    let mut all: u64 = 0;
    for (index, (layer, number)) in order.iter().enumerate() {
        let picks = u64::from(held_out.layers[*layer][*number]);
        all += picks;
        if index < vram_experts {
            in_vram += picks;
        }
    }
    if all == 0 {
        return 0.0;
    }
    in_vram as f64 / all as f64
}

#[cfg(test)]
mod tests {
    use super::{ExpertUse, placing_order, share_in_vram};

    #[test]
    fn the_use_file_reads_what_it_writes() {
        let uses = ExpertUse {
            layers: vec![vec![3, 0, 7], vec![1, 1, 1]],
        };
        assert_eq!(uses.text(), "3 0 7\n1 1 1\n");
        let read = ExpertUse::parse(&uses.text()).expect("the file's own text parses");
        assert_eq!(read, uses);
    }

    #[test]
    fn adding_a_use_adds_each_count() {
        let mut sum = ExpertUse {
            layers: vec![vec![3, 0, 7], vec![1, 1, 1]],
        };
        sum.add(&ExpertUse {
            layers: vec![vec![1, 2, 3], vec![0, 0, 9]],
        });
        assert_eq!(sum.layers, vec![vec![4, 2, 10], vec![1, 1, 10]]);
    }

    #[test]
    fn a_bad_use_file_is_refused_with_its_line() {
        let rows = [
            (
                "1 2\n3 x\n",
                "expert-use.txt line 2: \"x\" is not a whole number",
            ),
            (
                "1 2\n-3 4\n",
                "expert-use.txt line 2: \"-3\" is not a whole number",
            ),
            (
                "1.5 2\n",
                "expert-use.txt line 1: \"1.5\" is not a whole number",
            ),
        ];
        for (text, want) in rows {
            let reason = ExpertUse::parse(text).expect_err("a bad word is refused");
            assert_eq!(reason, want);
        }
    }

    #[test]
    fn experts_are_ordered_by_use_then_layer_then_number() {
        let uses = ExpertUse {
            layers: vec![vec![0, 5, 5], vec![9, 0, 5]],
        };
        let by_use = placing_order(Some(&uses), &[3, 3]).expect("the table has the model's shape");
        assert_eq!(by_use, vec![(1, 0), (0, 1), (0, 2), (1, 2), (0, 0), (1, 1)]);
        let by_layer = placing_order(None, &[3, 3]).expect("no file has no shape to refuse");
        assert_eq!(
            by_layer,
            vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
        );
    }

    #[test]
    fn a_use_table_of_the_wrong_shape_is_refused() {
        let rows = [
            (
                "1 2 3\n",
                "expert-use.txt has 1 lines, the model has 2 layers with experts",
            ),
            (
                "1 2 3\n1 2\n",
                "expert-use.txt line 2: 2 numbers, the layer has 3 experts",
            ),
            (
                "1 2 3\n\n",
                "expert-use.txt line 2: 0 numbers, the layer has 3 experts",
            ),
        ];
        for (text, want) in rows {
            let uses = ExpertUse::parse(text).expect("the words are whole numbers");
            let reason = placing_order(Some(&uses), &[3, 3]).expect_err("the shape is refused");
            assert_eq!(reason, want);
        }
    }

    #[test]
    fn the_share_in_vram_follows_the_order() {
        let uses = ExpertUse {
            layers: vec![vec![0, 5, 5], vec![9, 0, 5]],
        };
        let order = placing_order(Some(&uses), &[3, 3]).expect("the table has the model's shape");
        let ones = ExpertUse {
            layers: vec![vec![1, 1, 1], vec![1, 1, 1]],
        };
        assert_eq!(share_in_vram(&order, 2, &ones), 2.0 / 6.0);
        let spread = ExpertUse {
            layers: vec![vec![0, 4, 0], vec![6, 0, 0]],
        };
        assert_eq!(share_in_vram(&order, 2, &spread), 1.0);
        let none = ExpertUse {
            layers: vec![vec![0; 3], vec![0; 3]],
        };
        assert_eq!(share_in_vram(&order, 2, &none), 0.0);
    }
}
