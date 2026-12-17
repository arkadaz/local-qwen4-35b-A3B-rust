use memmap2::{Advice, Mmap, UncheckedAdvice};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::os::fd::AsRawFd;

const PAGE_BYTES: usize = 4096;
const RESIDENT_FLAG: u8 = 1;
const HEADER_PREFIX_BYTES: usize = 8;
const HEADER_ALIGN_BYTES: usize = 8;
const METADATA_KEY: &str = "__metadata__";
const POSIX_FADV_DONTNEED: i32 = 4;
const FROM_START: i64 = 0;
const TO_END: i64 = 0;
const READ_CHUNK_BYTES: usize = 8_388_608;

unsafe extern "C" {
    fn mincore(addr: *mut u8, length: usize, resident: *mut u8) -> i32;
    fn posix_fadvise(fd: i32, offset: i64, length: i64, advice: i32) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dtype {
    Bf16,
    I64,
    U8,
    F8E4M3,
    F32,
}

impl Dtype {
    pub fn name(self) -> &'static str {
        match self {
            Dtype::Bf16 => "BF16",
            Dtype::I64 => "I64",
            Dtype::U8 => "U8",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::F32 => "F32",
        }
    }

    pub fn size(self) -> usize {
        match self {
            Dtype::Bf16 => 2,
            Dtype::I64 => 8,
            Dtype::U8 => 1,
            Dtype::F8E4M3 => 1,
            Dtype::F32 => 4,
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl Tensor {
    pub fn numbers(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct WeightFile {
    pub path: String,
    pub tensors: Vec<Tensor>,
    data_start: usize,
    map: Mmap,
}

impl WeightFile {
    pub fn open(path: &str) -> Result<WeightFile, String> {
        let map = match map_file(path) {
            Ok(map) => map,
            Err(reason) => return Err(format!("{path}: {reason}")),
        };
        let prefix: [u8; HEADER_PREFIX_BYTES] = map[..HEADER_PREFIX_BYTES]
            .try_into()
            .expect("map_file refuses a file under 8 bytes");
        let header_len = u64::from_le_bytes(prefix);
        let bytes_after_prefix = (map.len() - HEADER_PREFIX_BYTES) as u64;
        if header_len > bytes_after_prefix {
            return Err(format!(
                "{path}: header length {header_len} does not fit in the file of {} bytes",
                map.len()
            ));
        }
        let data_start = HEADER_PREFIX_BYTES + header_len as usize;
        let header = match header_object(&map[HEADER_PREFIX_BYTES..data_start]) {
            Ok(header) => header,
            Err(reason) => return Err(format!("{path}: {reason}")),
        };
        let mut tensors = Vec::new();
        for (name, entry) in header {
            if name == METADATA_KEY {
                continue;
            }
            let tensor = match read_tensor(&name, &entry) {
                Ok(tensor) => tensor,
                Err(reason) => return Err(format!("{path}: {reason}")),
            };
            tensors.push(tensor);
        }
        Ok(WeightFile {
            path: path.to_string(),
            tensors,
            data_start,
            map,
        })
    }

    fn tensor_named(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8], String> {
        let tensor = match self.tensor_named(name) {
            Some(tensor) => tensor,
            None => return Err(format!("{}: no tensor named {name}", self.path)),
        };
        let data_bytes = self.map.len() - self.data_start;
        if tensor.end > data_bytes {
            return Err(format!(
                "{}: tensor {name}: data_offsets {}..{} are past the end of the file's {data_bytes} data bytes",
                self.path, tensor.start, tensor.end
            ));
        }
        let from = self.data_start + tensor.start;
        let to = self.data_start + tensor.end;
        Ok(&self.map[from..to])
    }

    pub fn advise_random(&self, name: &str) -> Result<(), String> {
        let tensor = match self.tensor_named(name) {
            Some(tensor) => tensor,
            None => return Err(format!("{}: no tensor named {name}", self.path)),
        };
        let start_byte = self.data_start + tensor.start;
        let length_bytes = tensor.end - tensor.start;
        match self
            .map
            .advise_range(Advice::Random, start_byte, length_bytes)
        {
            Ok(()) => Ok(()),
            Err(error) => Err(format!("{}: cannot advise {name}: {error}", self.path)),
        }
    }

    fn page_in_memory(&self, page: usize) -> bool {
        let mut resident = 0;
        let address = unsafe { self.map.as_ptr().add(page * PAGE_BYTES) }.cast_mut();
        let status = unsafe { mincore(address, 1, &raw mut resident) };
        status == 0 && resident & RESIDENT_FLAG != 0
    }

    fn read_ahead(&self, start: usize, length: usize) -> Result<(), String> {
        let first_page = start / PAGE_BYTES;
        let last_page = (start + length - 1) / PAGE_BYTES;
        if (first_page..=last_page).all(|page| self.page_in_memory(page)) {
            return Ok(());
        }
        match self.map.advise_range(Advice::WillNeed, start, length) {
            Ok(()) => Ok(()),
            Err(error) => Err(format!("{}: cannot read ahead: {error}", self.path)),
        }
    }

    pub fn read_through(&self, name: &str) -> Result<(), String> {
        let tensor = match self.tensor_named(name) {
            Some(tensor) => tensor,
            None => return Err(format!("{}: no tensor named {name}", self.path)),
        };
        let length = tensor.end - tensor.start;
        match self.bytes(name) {
            Ok(_) => {}
            Err(reason) => return Err(reason),
        }
        let mut file = match File::open(&self.path) {
            Ok(file) => file,
            Err(error) => return Err(format!("{}: cannot open: {error}", self.path)),
        };
        match file.seek(SeekFrom::Start((self.data_start + tensor.start) as u64)) {
            Ok(_) => {}
            Err(error) => return Err(format!("{}: cannot seek to {name}: {error}", self.path)),
        }
        let mut buffer = vec![0u8; length.min(READ_CHUNK_BYTES)];
        for offset in (0..length).step_by(READ_CHUNK_BYTES) {
            let chunk = (length - offset).min(READ_CHUNK_BYTES);
            match file.read_exact(&mut buffer[..chunk]) {
                Ok(()) => {}
                Err(error) => return Err(format!("{}: cannot read {name}: {error}", self.path)),
            }
        }
        Ok(())
    }

    pub fn forget(&self) -> Result<(), String> {
        match unsafe { self.map.unchecked_advise(UncheckedAdvice::DontNeed) } {
            Ok(()) => {}
            Err(error) => return Err(format!("{}: cannot unmap the pages: {error}", self.path)),
        }
        let file = match File::open(&self.path) {
            Ok(file) => file,
            Err(error) => return Err(format!("{}: cannot open: {error}", self.path)),
        };
        let status =
            unsafe { posix_fadvise(file.as_raw_fd(), FROM_START, TO_END, POSIX_FADV_DONTNEED) };
        match status {
            0 => Ok(()),
            _ => Err(format!("{}: posix_fadvise returned {status}", self.path)),
        }
    }
}

pub struct Span {
    file: usize,
    start: usize,
    length: usize,
}

pub struct WeightSet {
    pub config_json: String,
    files: Vec<WeightFile>,
    location_of: HashMap<String, (usize, usize)>,
}

impl WeightSet {
    pub fn open_dir(dir: &str) -> Result<WeightSet, String> {
        let config_path = format!("{dir}/config.json");
        let config_json = match std::fs::read_to_string(&config_path) {
            Ok(text) => text,
            Err(error) => return Err(format!("{config_path}: {error}")),
        };
        let paths = match safetensors_paths(dir) {
            Ok(paths) => paths,
            Err(reason) => return Err(format!("{dir}: {reason}")),
        };
        let mut files = Vec::new();
        let mut location_of = HashMap::new();
        for path in &paths {
            let file = match WeightFile::open(path) {
                Ok(file) => file,
                Err(reason) => return Err(format!("{dir}: {reason}")),
            };
            for (index, tensor) in file.tensors.iter().enumerate() {
                location_of.insert(tensor.name.clone(), (files.len(), index));
            }
            files.push(file);
        }
        Ok(WeightSet {
            config_json,
            files,
            location_of,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> {
        match self.location_of.get(name) {
            Some((file_index, tensor_index)) => Ok(&self.files[*file_index].tensors[*tensor_index]),
            None => Err(format!("no tensor named {name}")),
        }
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8], String> {
        match self.location_of.get(name) {
            Some((file_index, _)) => self.files[*file_index].bytes(name),
            None => Err(format!("no tensor named {name}")),
        }
    }

    pub fn span(&self, name: &str) -> Result<Span, String> {
        let bytes = self.bytes(name)?;
        let (file, _) = self.location_of[name];
        let start = bytes.as_ptr() as usize - self.files[file].map.as_ptr() as usize;
        let length = bytes.len();
        Ok(Span {
            file,
            start,
            length,
        })
    }

    pub fn span_bytes(&self, span: &Span) -> &[u8] {
        &self.files[span.file].map[span.start..span.start + span.length]
    }

    pub fn read_ahead(&self, span: &Span, part: Range<usize>) -> Result<(), String> {
        self.files[span.file].read_ahead(span.start + part.start, part.len())
    }

    pub fn tensors(&self) -> Vec<&Tensor> {
        let mut tensors = Vec::new();
        for file in &self.files {
            for tensor in &file.tensors {
                tensors.push(tensor);
            }
        }
        tensors
    }

    pub fn advise_random(&self, name: &str) -> Result<(), String> {
        match self.location_of.get(name) {
            Some((file_index, _)) => self.files[*file_index].advise_random(name),
            None => Err(format!("no tensor named {name}")),
        }
    }

    pub fn read_through(&self, name: &str) -> Result<(), String> {
        match self.location_of.get(name) {
            Some((file_index, _)) => self.files[*file_index].read_through(name),
            None => Err(format!("no tensor named {name}")),
        }
    }

    pub fn forget(&self) -> Result<(), String> {
        for file in &self.files {
            match file.forget() {
                Ok(()) => {}
                Err(reason) => return Err(reason),
            }
        }
        Ok(())
    }
}

fn safetensors_paths(dir: &str) -> Result<Vec<String>, String> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) => return Err(format!("cannot list: {error}")),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let path = match entry {
            Ok(entry) => entry.path(),
            Err(error) => return Err(format!("cannot list: {error}")),
        };
        if path.extension() == Some(OsStr::new("safetensors")) {
            paths.push(path.to_string_lossy().into_owned());
        }
    }
    paths.sort();
    Ok(paths)
}

pub struct NewTensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl NewTensor {
    pub fn new(name: &str, dtype: Dtype, shape: Vec<usize>) -> NewTensor {
        NewTensor {
            name: name.to_string(),
            dtype,
            shape,
        }
    }
}

pub fn header_bytes(tensors: &[NewTensor]) -> Result<Vec<u8>, String> {
    let mut entries = Map::new();
    let mut start: usize = 0;
    for tensor in tensors {
        let end = match tensor_end(start, &tensor.shape, tensor.dtype) {
            Some(end) => end,
            None => {
                return Err(format!(
                    "tensor {}: shape {:?} of {} does not fit in usize",
                    tensor.name,
                    tensor.shape,
                    tensor.dtype.name()
                ));
            }
        };
        let entry = json!({
            "dtype": tensor.dtype.name(),
            "shape": tensor.shape,
            "data_offsets": [start, end],
        });
        entries.insert(tensor.name.clone(), entry);
        start = end;
    }
    let text =
        serde_json::to_string(&entries).expect("a map of names, numbers and strings is JSON");
    let padded_len = text.len().next_multiple_of(HEADER_ALIGN_BYTES);
    let mut header = (padded_len as u64).to_le_bytes().to_vec();
    header.extend_from_slice(text.as_bytes());
    header.resize(HEADER_PREFIX_BYTES + padded_len, b' ');
    Ok(header)
}

fn map_file(path: &str) -> Result<Mmap, String> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) => return Err(format!("cannot open: {error}")),
    };
    let len = match file.metadata() {
        Ok(metadata) => metadata.len(),
        Err(error) => return Err(format!("cannot read the size: {error}")),
    };
    if len < HEADER_PREFIX_BYTES as u64 {
        return Err(format!(
            "{len} bytes, a safetensors file needs at least {HEADER_PREFIX_BYTES}"
        ));
    }
    match unsafe { Mmap::map(&file) } {
        Ok(map) => Ok(map),
        Err(error) => Err(format!("cannot map: {error}")),
    }
}

fn header_object(bytes: &[u8]) -> Result<Map<String, Value>, String> {
    let header = match serde_json::from_slice::<Value>(bytes) {
        Ok(header) => header,
        Err(error) => return Err(format!("header is not valid JSON: {error}")),
    };
    match header {
        Value::Object(entries) => Ok(entries),
        _ => Err("header is not a JSON object".to_string()),
    }
}

fn read_tensor(name: &str, entry: &Value) -> Result<Tensor, String> {
    let dtype_text = match entry.get("dtype") {
        Some(Value::String(text)) => Some(text.as_str()),
        _ => None,
    };
    let shape = number_list(entry.get("shape"));
    let offsets = number_list(entry.get("data_offsets"));
    let (dtype_text, shape, start, end) = match (dtype_text, shape, offsets.as_deref()) {
        (Some(dtype_text), Some(shape), Some(&[start, end])) => (dtype_text, shape, start, end),
        _ => {
            return Err(format!(
                "tensor {name}: needs a dtype string, a shape list and two data_offsets"
            ));
        }
    };
    let dtype = match dtype_text {
        "BF16" => Dtype::Bf16,
        "I64" => Dtype::I64,
        "U8" => Dtype::U8,
        "F8_E4M3" => Dtype::F8E4M3,
        "F32" => Dtype::F32,
        other => {
            return Err(format!(
                "tensor {name}: dtype {other} is not BF16, I64, U8, F8_E4M3 or F32"
            ));
        }
    };
    if tensor_end(start, &shape, dtype) != Some(end) {
        return Err(format!(
            "tensor {name}: data_offsets {start}..{end} do not fit shape {shape:?} of {}",
            dtype.name()
        ));
    }
    Ok(Tensor {
        name: name.to_string(),
        dtype,
        shape,
        start,
        end,
    })
}

fn number_list(value: Option<&Value>) -> Option<Vec<usize>> {
    let items = match value {
        Some(Value::Array(items)) => items,
        _ => return None,
    };
    let mut numbers = Vec::new();
    for item in items {
        match whole_number(item) {
            Some(number) => numbers.push(number),
            _ => return None,
        }
    }
    Some(numbers)
}

pub fn whole_number(value: &Value) -> Option<usize> {
    let number = match value.as_u64() {
        Some(number) => number,
        _ => return None,
    };
    let whole = match usize::try_from(number) {
        Ok(whole) => whole,
        Err(_) => return None,
    };
    Some(whole)
}

fn byte_count(shape: &[usize], dtype: Dtype) -> Option<usize> {
    let mut numbers: usize = 1;
    for dim in shape {
        numbers = match numbers.checked_mul(*dim) {
            Some(product) => product,
            _ => return None,
        };
    }
    numbers.checked_mul(dtype.size())
}

fn tensor_end(start: usize, shape: &[usize], dtype: Dtype) -> Option<usize> {
    match byte_count(shape, dtype) {
        Some(bytes) => start.checked_add(bytes),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Dtype, NewTensor, PAGE_BYTES, RESIDENT_FLAG, Tensor, WeightFile, WeightSet, header_bytes,
        mincore,
    };
    use safetensors::tensor::TensorView;
    use safetensors::{Dtype as CrateDtype, SafeTensors};
    use std::collections::HashMap;

    fn temp_file(label: &str, bytes: &[u8]) -> String {
        let path = std::env::temp_dir().join(format!("local-llm-weights-{label}.safetensors"));
        std::fs::write(&path, bytes).expect("write a test file");
        path.to_str().expect("a UTF-8 path").to_string()
    }

    fn file_with_header(json: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(json.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    fn refusal(path: &str) -> String {
        match WeightFile::open(path) {
            Ok(_) => panic!("{path} was opened"),
            Err(reason) => reason,
        }
    }

    fn tensor_at(name: &str, dtype: Dtype, shape: Vec<usize>, start: usize, end: usize) -> Tensor {
        Tensor {
            name: name.to_string(),
            dtype,
            shape,
            start,
            end,
        }
    }

    fn crate_file_bytes() -> Vec<u8> {
        let w: [u8; 12] = [
            0x80, 0x3F, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40, 0xA0, 0x40, 0xC0, 0x40,
        ];
        let ids: [u8; 16] = [7, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0];
        let bytes: [u8; 3] = [1, 2, 3];
        let fp8: [u8; 2] = [0x38, 0x7E];
        let scale: [u8; 4] = 1.0f32.to_le_bytes();
        let w_view = TensorView::new(CrateDtype::BF16, vec![2, 3], &w).expect("a view of w");
        let ids_view = TensorView::new(CrateDtype::I64, vec![2], &ids).expect("a view of ids");
        let bytes_view = TensorView::new(CrateDtype::U8, vec![3], &bytes).expect("a view of bytes");
        let fp8_view = TensorView::new(CrateDtype::F8_E4M3, vec![2], &fp8).expect("a view of fp8");
        let scale_view =
            TensorView::new(CrateDtype::F32, vec![1], &scale).expect("a view of scale");
        let metadata = HashMap::from([("format".to_string(), "pt".to_string())]);
        safetensors::serialize(
            [
                ("w", w_view),
                ("ids", ids_view),
                ("bytes", bytes_view),
                ("fp8", fp8_view),
                ("scale", scale_view),
            ],
            Some(metadata),
        )
        .expect("the crate writes the file")
    }

    #[test]
    fn open_refuses_a_bad_file() {
        let rows = [
            (
                vec![1, 2, 3],
                "3 bytes, a safetensors file needs at least 8",
            ),
            (
                [100u64.to_le_bytes().to_vec(), vec![0; 10]].concat(),
                "header length 100 does not fit in the file of 18 bytes",
            ),
            (file_with_header("nope", &[]), "header is not valid JSON"),
            (file_with_header("[]", &[]), "header is not a JSON object"),
            (
                file_with_header(r#"{"w":{"dtype":"BF16","data_offsets":[0,2]}}"#, &[]),
                "tensor w: needs a dtype string, a shape list and two data_offsets",
            ),
            (
                file_with_header(
                    r#"{"w":{"dtype":"F16","shape":[1],"data_offsets":[0,4]}}"#,
                    &[],
                ),
                "tensor w: dtype F16 is not BF16, I64, U8, F8_E4M3 or F32",
            ),
            (
                file_with_header(
                    r#"{"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,10]}}"#,
                    &[],
                ),
                "tensor w: data_offsets 0..10 do not fit shape [2, 3] of BF16",
            ),
            (
                file_with_header(
                    r#"{"w":{"dtype":"BF16","shape":[1],"data_offsets":[18446744073709551615,1]}}"#,
                    &[],
                ),
                "tensor w: data_offsets 18446744073709551615..1 do not fit shape [1] of BF16",
            ),
            (
                file_with_header(
                    r#"{"w":{"dtype":"BF16","shape":[4294967296,4294967296,4294967296],"data_offsets":[0,0]}}"#,
                    &[],
                ),
                "tensor w: data_offsets 0..0 do not fit shape [4294967296, 4294967296, 4294967296] of BF16",
            ),
            (
                file_with_header(
                    r#"{"w":{"dtype":"BF16","shape":[9223372036854775808],"data_offsets":[0,0]}}"#,
                    &[],
                ),
                "tensor w: data_offsets 0..0 do not fit shape [9223372036854775808] of BF16",
            ),
        ];
        for (index, (bytes, reason)) in rows.iter().enumerate() {
            let path = temp_file(&format!("bad-{index}"), bytes);
            let err = refusal(&path);
            assert!(err.starts_with(&format!("{path}: {reason}")), "{err}");
            std::fs::remove_file(&path).expect("remove the test file");
        }
    }

    #[test]
    fn open_refuses_a_missing_file() {
        let path = std::env::temp_dir().join("local-llm-weights-no-such-file.safetensors");
        let path = path.to_str().expect("a UTF-8 path");
        let err = refusal(path);
        assert!(err.starts_with(&format!("{path}: cannot open")), "{err}");
    }

    #[test]
    fn reads_what_the_safetensors_crate_writes() {
        let bytes = crate_file_bytes();
        let path = temp_file("crate", &bytes);
        let file = WeightFile::open(&path).expect("open the crate's file");
        assert_eq!(
            file.tensors,
            vec![
                tensor_at("bytes", Dtype::U8, vec![3], 34, 37),
                tensor_at("fp8", Dtype::F8E4M3, vec![2], 32, 34),
                tensor_at("ids", Dtype::I64, vec![2], 0, 16),
                tensor_at("scale", Dtype::F32, vec![1], 16, 20),
                tensor_at("w", Dtype::Bf16, vec![2, 3], 20, 32),
            ]
        );
        let crate_file = SafeTensors::deserialize(&bytes).expect("the crate reads its file");
        for tensor in &file.tensors {
            let want = crate_file
                .tensor(&tensor.name)
                .expect("the crate has the tensor");
            assert_eq!(tensor.shape, want.shape());
            assert_eq!(file.bytes(&tensor.name), Ok(want.data()));
        }
        std::fs::remove_file(&path).expect("remove the test file");
    }

    #[test]
    fn bytes_refuses_what_it_cannot_read() {
        let bytes = crate_file_bytes();
        let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
        let cut_path = temp_file("cut", &bytes[..8 + header_len]);
        let cut = WeightFile::open(&cut_path).expect("open the cut file");
        let short_path = temp_file(
            "short",
            &file_with_header(
                r#"{"w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
                &[0],
            ),
        );
        let short = WeightFile::open(&short_path).expect("open the short file");
        let names: Vec<&str> = cut
            .tensors
            .iter()
            .map(|tensor| tensor.name.as_str())
            .collect();
        assert_eq!(names, ["bytes", "fp8", "ids", "scale", "w"]);
        let rows = [
            (&cut, "missing", "no tensor named missing"),
            (
                &cut,
                "w",
                "tensor w: data_offsets 20..32 are past the end of the file's 0 data bytes",
            ),
            (
                &short,
                "w",
                "tensor w: data_offsets 0..2 are past the end of the file's 1 data bytes",
            ),
        ];
        for (file, name, reason) in rows {
            let err = file.bytes(name).expect_err("the file refuses it");
            assert!(
                err.starts_with(&format!("{}: {reason}", file.path)),
                "{err}"
            );
        }
        std::fs::remove_file(&cut_path).expect("remove the test file");
        std::fs::remove_file(&short_path).expect("remove the test file");
    }

    #[test]
    fn header_bytes_makes_a_file_the_crate_reads() {
        let example = [
            NewTensor::new("w", Dtype::Bf16, vec![2, 3]),
            NewTensor::new("ids", Dtype::I64, vec![2]),
        ];
        let example_header = header_bytes(&example).expect("a header for the example");
        assert_eq!(example_header.len(), 128);
        assert_eq!(&example_header[..8], &120u64.to_le_bytes());

        let tensors = [
            NewTensor::new("w", Dtype::Bf16, vec![2, 3]),
            NewTensor::new("ids", Dtype::I64, vec![2]),
            NewTensor::new("bytes", Dtype::U8, vec![3]),
            NewTensor::new("fp8", Dtype::F8E4M3, vec![2]),
            NewTensor::new("scale", Dtype::F32, vec![1]),
        ];
        let header = header_bytes(&tensors).expect("a header for five dtypes");
        let data: Vec<u8> = (0..37).collect();
        let bytes = [header, data.clone()].concat();
        let path = temp_file("header", &bytes);
        let file = WeightFile::open(&path).expect("open our file");
        let crate_file = SafeTensors::deserialize(&bytes).expect("the crate reads our file");
        let rows = [
            ("w", Dtype::Bf16, CrateDtype::BF16, vec![2, 3], 0, 12),
            ("ids", Dtype::I64, CrateDtype::I64, vec![2], 12, 28),
            ("bytes", Dtype::U8, CrateDtype::U8, vec![3], 28, 31),
            ("fp8", Dtype::F8E4M3, CrateDtype::F8_E4M3, vec![2], 31, 33),
            ("scale", Dtype::F32, CrateDtype::F32, vec![1], 33, 37),
        ];
        for (name, dtype, crate_dtype, shape, start, end) in rows {
            let tensor = tensor_at(name, dtype, shape.clone(), start, end);
            assert!(file.tensors.contains(&tensor), "{name}: {:?}", file.tensors);
            let want = crate_file.tensor(name).expect("the crate has the tensor");
            assert_eq!(want.dtype(), crate_dtype);
            assert_eq!(want.shape(), shape);
            assert_eq!(want.data(), &data[start..end]);
            assert_eq!(file.bytes(name), Ok(&data[start..end]));
        }
        std::fs::remove_file(&path).expect("remove the test file");
    }

    #[test]
    fn header_bytes_refuses_a_size_that_overflows() {
        let rows = [
            (
                vec![NewTensor::new(
                    "w",
                    Dtype::Bf16,
                    vec![4294967296, 4294967296, 4294967296],
                )],
                "tensor w: shape [4294967296, 4294967296, 4294967296] of BF16 does not fit in usize",
            ),
            (
                vec![
                    NewTensor::new("a", Dtype::Bf16, vec![4611686018427387904]),
                    NewTensor::new("b", Dtype::Bf16, vec![4611686018427387904]),
                ],
                "tensor b: shape [4611686018427387904] of BF16 does not fit in usize",
            ),
        ];
        for (tensors, reason) in rows {
            assert_eq!(header_bytes(&tensors), Err(reason.to_string()));
        }
    }

    #[test]
    fn weight_set_finds_each_tensor_in_its_file_and_refuses_an_unknown_name() {
        let dir = std::env::temp_dir().join("local-llm-weight-set");
        std::fs::create_dir_all(&dir).expect("make the test folder");
        let w = file_with_header(
            r#"{"w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
            &[1, 2],
        );
        let ids = file_with_header(
            r#"{"ids":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}"#,
            &[7, 0, 0, 0, 0, 0, 0, 0],
        );
        std::fs::write(dir.join("a.safetensors"), w).expect("write a test file");
        std::fs::write(dir.join("b.safetensors"), ids).expect("write a test file");
        std::fs::write(dir.join("config.json"), r#"{"text_config":{}}"#).expect("write the config");
        let set =
            WeightSet::open_dir(dir.to_str().expect("a UTF-8 path")).expect("open the folder");
        assert_eq!(set.config_json, r#"{"text_config":{}}"#);
        assert_eq!(set.tensor("ids").expect("ids").shape, vec![1]);
        assert_eq!(set.bytes("w"), Ok(&[1u8, 2][..]));
        assert_eq!(set.bytes("ids"), Ok(&[7u8, 0, 0, 0, 0, 0, 0, 0][..]));
        assert_eq!(
            set.tensor("nope").err(),
            Some("no tensor named nope".to_string())
        );
        assert_eq!(set.bytes("nope"), Err("no tensor named nope".to_string()));
        assert_eq!(set.advise_random("w"), Ok(()));
        assert_eq!(
            set.advise_random("nope"),
            Err("no tensor named nope".to_string())
        );
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    fn resident_pages(bytes: &[u8]) -> usize {
        let first_page = bytes.as_ptr() as usize & !(PAGE_BYTES - 1);
        let end = bytes.as_ptr() as usize + bytes.len();
        let pages = (end - first_page).div_ceil(PAGE_BYTES);
        let mut residency = vec![0u8; pages];
        let address = first_page as *mut u8;
        let status = unsafe { mincore(address, pages * PAGE_BYTES, residency.as_mut_ptr()) };
        assert_eq!(status, 0, "mincore must answer for the mapped file");
        residency
            .iter()
            .filter(|page| **page & RESIDENT_FLAG != 0)
            .count()
    }

    fn resident_megabytes(bytes: &[u8]) -> usize {
        const MEGABYTE: usize = 1024 * 1024;
        resident_pages(bytes) * PAGE_BYTES / MEGABYTE
    }

    #[test]
    fn random_advice_stops_the_read_ahead_of_a_mapped_file() {
        const SIZE: usize = 33_554_432;
        const MIDDLE: usize = SIZE / 2;
        const READ_AHEAD_PAGES_AT_LEAST: usize = 256;
        const RANDOM_PAGES_AT_MOST: usize = 16;
        let path = std::env::temp_dir().join("local-llm-weights-random.safetensors");
        let header = header_bytes(&[NewTensor::new("w", Dtype::U8, vec![SIZE])])
            .expect("a header for the test tensor");
        std::fs::write(&path, &header).expect("write the header");
        let grow = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open the test file to grow it");
        grow.set_len((header.len() + SIZE) as u64)
            .expect("make the file sparse");
        let file =
            WeightFile::open(path.to_str().expect("a UTF-8 path")).expect("open the test file");
        file.forget().expect("start with no pages");
        let bytes = file.bytes("w").expect("the test tensor");
        assert_eq!(bytes[MIDDLE], 0, "a sparse file reads as zeros");
        let with_read_ahead = resident_pages(bytes);
        file.forget().expect("forget the pages");
        file.advise_random("w").expect("advise the test tensor");
        assert_eq!(bytes[MIDDLE], 0, "a sparse file reads as zeros");
        let with_random_advice = resident_pages(bytes);
        assert!(
            with_read_ahead >= READ_AHEAD_PAGES_AT_LEAST,
            "one byte read pulled {with_read_ahead} pages, the read-ahead should pull at least {READ_AHEAD_PAGES_AT_LEAST}"
        );
        assert!(
            with_random_advice <= RANDOM_PAGES_AT_MOST,
            "after random advice one byte read pulled {with_random_advice} pages, at most {RANDOM_PAGES_AT_MOST} expected"
        );
        assert!(
            file.advise_random("nope").is_err(),
            "an unknown tensor name is refused"
        );
        std::fs::remove_file(&path).expect("remove the test file");
    }

    #[test]
    fn reading_a_tensor_through_fills_its_cache_although_the_map_is_random() {
        const SIZE: usize = 33_554_432;
        let path = std::env::temp_dir().join("local-llm-weights-through.safetensors");
        let header = header_bytes(&[NewTensor::new("w", Dtype::U8, vec![SIZE])])
            .expect("a header for the test tensor");
        std::fs::write(&path, &header).expect("write the header");
        let grow = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open the test file to grow it");
        grow.set_len((header.len() + SIZE) as u64)
            .expect("make the file sparse");
        let file =
            WeightFile::open(path.to_str().expect("a UTF-8 path")).expect("open the test file");
        file.forget().expect("start with no pages");
        file.advise_random("w").expect("advise the test tensor");
        file.read_through("w").expect("read the test tensor");
        let bytes = file.bytes("w").expect("the test tensor");
        assert!(
            resident_pages(bytes) >= SIZE / PAGE_BYTES,
            "reading the tensor through left {} of its pages in the cache",
            resident_pages(bytes)
        );
        assert!(
            file.read_through("nope").is_err(),
            "an unknown tensor name is refused"
        );
        std::fs::remove_file(&path).expect("remove the test file");
    }

    #[test]
    fn forget_frees_the_page_cache_of_a_mapped_file() {
        const SIZE: usize = 268_435_456;
        const AT_LEAST_MEGABYTES: usize = 200;
        let path = std::env::temp_dir().join("local-llm-weights-forget.safetensors");
        let header = header_bytes(&[NewTensor::new("w", Dtype::U8, vec![SIZE])])
            .expect("a header for the test tensor");
        std::fs::write(&path, &header).expect("write the header");
        let grow = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open the test file to grow it");
        grow.set_len((header.len() + SIZE) as u64)
            .expect("make the file sparse");
        let file =
            WeightFile::open(path.to_str().expect("a UTF-8 path")).expect("open the test file");
        let bytes = file.bytes("w").expect("the test tensor");
        let before = resident_megabytes(bytes);
        let sum: u64 = bytes
            .iter()
            .step_by(PAGE_BYTES)
            .map(|byte| u64::from(*byte))
            .sum();
        let touched = resident_megabytes(bytes);
        file.forget().expect("forget the pages");
        let after = resident_megabytes(bytes);
        assert_eq!(sum, 0, "a sparse file reads as zeros");
        assert!(
            touched >= before + AT_LEAST_MEGABYTES,
            "reading the file moved the cache from {before} to {touched} MB"
        );
        assert!(
            touched >= after + AT_LEAST_MEGABYTES,
            "forget moved the cache from {touched} to {after} MB"
        );
        std::fs::remove_file(&path).expect("remove the test file");
    }
}
