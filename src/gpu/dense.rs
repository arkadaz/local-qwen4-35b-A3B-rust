use super::{
    BLOCK_THREADS, CHUNK_COLUMNS, DENSE_CHUNK, Gpu, Matrix, QUANT_BLOCK, ROUND_WIDTH,
    WARPS_PER_BLOCK, WORD_BYTES, Weights, checked_columns, launch_blocks, matrix_bytes,
};
use cuda_core::DeviceBuffer;

pub struct Quantized {
    words: DeviceBuffer<u32>,
}

fn quantized_words(values: usize) -> usize {
    values / WORD_BYTES + values / QUANT_BLOCK
}

fn checked_quantized(what: &str, q: &Quantized, values: usize) {
    let needed = quantized_words(values);
    if q.words.len() < needed {
        panic!(
            "{what} needs {needed} quantized words for {values} values, the buffer holds {}",
            q.words.len()
        );
    }
}

fn is_dense_matrix(matrix: &Matrix) -> bool {
    let is_int8 = match &matrix.weights {
        Weights::Int8 { .. } => true,
        Weights::Bf16 { .. } => false,
    };
    is_int8 && matrix.cols.is_multiple_of(DENSE_CHUNK)
}

fn checked_dense(name: &str, matrix: &Matrix) {
    let is_int8 = matches!(&matrix.weights, Weights::Int8 { .. });
    if !is_int8 || !matrix.cols.is_multiple_of(QUANT_BLOCK) {
        panic!(
            "{name} ({} x {}) is not dense: the dense kernels need 8 bits and columns in whole {QUANT_BLOCK}-value blocks",
            matrix.rows, matrix.cols
        );
    }
}

fn int8_parts<'a>(
    name: &str,
    matrix: &'a Matrix,
) -> (&'a DeviceBuffer<u32>, &'a DeviceBuffer<f32>) {
    match &matrix.weights {
        Weights::Int8 { words, row_scales } => (words, row_scales),
        Weights::Bf16 { .. } => panic!(
            "{name} ({} x {}) is in BF16, the dense kernels read 8 bits",
            matrix.rows, matrix.cols
        ),
    }
}

impl Gpu {
    pub fn quantized(&self, values: usize) -> Quantized {
        let words = DeviceBuffer::<u32>::zeroed(&self.stream, quantized_words(values))
            .expect("allocate the quantized input on the GPU");
        Quantized { words }
    }

    pub fn quantize(&self, x: &DeviceBuffer<f32>, q: &mut Quantized) {
        if !x.len().is_multiple_of(QUANT_BLOCK) {
            panic!(
                "quantize takes whole blocks of {QUANT_BLOCK} values, got {}",
                x.len()
            );
        }
        checked_quantized("quantize", q, x.len());
        let threads = x.len() / WORD_BYTES;
        unsafe {
            self.module.quantize_activation(
                &self.stream,
                launch_blocks(threads.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
                x,
                &mut q.words,
            )
        }
        .expect("launch quantize_activation");
    }

    pub fn is_dense(&self, name: &str) -> bool {
        is_dense_matrix(self.matrix(name))
    }

    pub fn is_dense_tiles(&self, name: &str) -> bool {
        let matrix = self.matrix(name);
        let is_int8 = matches!(&matrix.weights, Weights::Int8 { .. });
        is_int8 && matrix.cols.is_multiple_of(QUANT_BLOCK)
    }

    pub fn multiply_dense(&self, name: &str, q: &Quantized, y: &mut DeviceBuffer<f32>) {
        let matrix = self.matrix(name);
        let columns = y.len() / matrix.rows;
        checked_columns(name, matrix, columns * matrix.cols, y.len());
        checked_quantized(name, q, columns * matrix.cols);
        self.count_reads(matrix_bytes(matrix));
        let (words, row_scales) = int8_parts(name, matrix);
        if columns <= ROUND_WIDTH && is_dense_matrix(matrix) {
            unsafe {
                self.module.dense_matmul(
                    &self.stream,
                    launch_blocks(matrix.rows.div_ceil(WARPS_PER_BLOCK), BLOCK_THREADS),
                    words,
                    row_scales,
                    &q.words,
                    y,
                )
            }
            .expect("launch dense_matmul");
        } else {
            checked_dense(name, matrix);
            let tiles = matrix.rows.div_ceil(16);
            let groups = CHUNK_COLUMNS / ROUND_WIDTH;
            if tiles <= 64 {
                unsafe {
                    self.module.dense_matmul_split_tiles(
                        &self.stream,
                        launch_blocks((tiles * groups).div_ceil(WARPS_PER_BLOCK), BLOCK_THREADS),
                        words,
                        row_scales,
                        &q.words,
                        &mut *y,
                    )
                }
                .expect("launch dense_matmul_split_tiles");
            } else {
                unsafe {
                    self.module.dense_matmul_tiles(
                        &self.stream,
                        launch_blocks(tiles.div_ceil(WARPS_PER_BLOCK), BLOCK_THREADS),
                        words,
                        row_scales,
                        &q.words,
                        &mut *y,
                    )
                }
                .expect("launch dense_matmul_tiles");
            }
        }
    }

    pub fn multiply_dense_pair(
        &self,
        a: &str,
        b: &str,
        q: &Quantized,
        y_a: &mut DeviceBuffer<f32>,
        y_b: &mut DeviceBuffer<f32>,
    ) {
        let matrix_a = self.matrix(a);
        let matrix_b = self.matrix(b);
        if matrix_a.cols != matrix_b.cols {
            panic!(
                "{a} has {} columns and {b} has {}, a pair takes one width",
                matrix_a.cols, matrix_b.cols
            );
        }
        let columns = y_a.len() / matrix_a.rows;
        checked_columns(a, matrix_a, columns * matrix_a.cols, y_a.len());
        checked_columns(b, matrix_b, columns * matrix_b.cols, y_b.len());
        checked_quantized(a, q, columns * matrix_a.cols);
        self.count_reads(matrix_bytes(matrix_a));
        self.count_reads(matrix_bytes(matrix_b));
        let (words_a, scales_a) = int8_parts(a, matrix_a);
        let (words_b, scales_b) = int8_parts(b, matrix_b);
        let warps = matrix_a.rows + matrix_b.rows;
        if columns <= ROUND_WIDTH && is_dense_matrix(matrix_a) && is_dense_matrix(matrix_b) {
            unsafe {
                self.module.dense_matmul_pair(
                    &self.stream,
                    launch_blocks(warps.div_ceil(WARPS_PER_BLOCK), BLOCK_THREADS),
                    words_a,
                    scales_a,
                    words_b,
                    scales_b,
                    &q.words,
                    y_a,
                    y_b,
                )
            }
            .expect("launch dense_matmul_pair");
        } else {
            checked_dense(a, matrix_a);
            checked_dense(b, matrix_b);
            let tiles_a = matrix_a.rows.div_ceil(16);
            let tiles_b = matrix_b.rows.div_ceil(16);
            let tiles = tiles_a + tiles_b;
            let groups = CHUNK_COLUMNS / ROUND_WIDTH;
            if tiles <= 64 {
                unsafe {
                    self.module.dense_matmul_pair_split_tiles(
                        &self.stream,
                        launch_blocks((tiles * groups).div_ceil(WARPS_PER_BLOCK), BLOCK_THREADS),
                        words_a,
                        scales_a,
                        words_b,
                        scales_b,
                        &q.words,
                        &mut *y_a,
                        &mut *y_b,
                    )
                }
                .expect("launch dense_matmul_pair_split_tiles");
            } else {
                unsafe {
                    self.module.dense_matmul_pair_tiles(
                        &self.stream,
                        launch_blocks(tiles.div_ceil(WARPS_PER_BLOCK), BLOCK_THREADS),
                        words_a,
                        scales_a,
                        words_b,
                        scales_b,
                        &q.words,
                        &mut *y_a,
                        &mut *y_b,
                    )
                }
                .expect("launch dense_matmul_pair_tiles");
            }
        }
    }

    pub fn multiply_read(
        &self,
        name: &str,
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
        y: &mut DeviceBuffer<f32>,
    ) {
        match quantized {
            Some(q) if self.is_dense_tiles(name) => self.multiply_dense(name, q, y),
            _ => self.multiply(name, x, y),
        }
    }

    pub fn multiply_read_pair(
        &self,
        a: &str,
        b: &str,
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
        y_a: &mut DeviceBuffer<f32>,
        y_b: &mut DeviceBuffer<f32>,
    ) {
        match quantized {
            Some(q) if self.is_dense_tiles(a) && self.is_dense_tiles(b) => {
                self.multiply_dense_pair(a, b, q, y_a, y_b)
            }
            _ => {
                self.multiply_read(a, x, quantized, y_a);
                self.multiply_read(b, x, quantized, y_b);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::formats::{bf16_bytes_to_f32, quantize_int8_rows, to_bf16};
    use crate::gpu::tests::{fraction, write_folder};
    use crate::gpu::{Gpu, QUANT_BLOCK};
    use crate::weights::{Dtype, NewTensor, WeightSet};
    use cuda_core::DeviceBuffer;
    use std::path::PathBuf;

    const COLS: usize = 2048;
    const ROWS: usize = 44;
    const NAME: &str = "dense.rounding";

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| to_bf16(*value).to_le_bytes())
            .collect()
    }

    fn bf16_folder(
        dir_name: &str,
        matrices: &[(String, [usize; 2], Vec<u8>)],
    ) -> (WeightSet, PathBuf) {
        let mut named = Vec::new();
        let mut data = Vec::new();
        for (name, shape, bytes) in matrices {
            named.push(NewTensor::new(name, Dtype::Bf16, shape.to_vec()));
            data.extend_from_slice(bytes);
        }
        write_folder(dir_name, "{}", &named, data)
    }

    fn bits_of(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn host_quantize(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
        let mut codes = Vec::with_capacity(x.len());
        let mut scales = Vec::with_capacity(x.len() / QUANT_BLOCK);
        for block in x.chunks(QUANT_BLOCK) {
            let amax = block
                .iter()
                .fold(0.0f32, |largest, value| largest.max(value.abs()));
            let scale = amax / 127.0;
            scales.push(scale);
            for value in block {
                let code = if scale == 0.0 {
                    0.0
                } else {
                    (value / scale).round_ties_even()
                };
                codes.push(code.clamp(-127.0, 127.0) as i8);
            }
        }
        (codes, scales)
    }

    fn weight_values(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols).map(fraction).collect()
    }

    fn weight_matrix(dir_name: &str, name: &str, rows: usize, cols: usize) -> (WeightSet, PathBuf) {
        let matrices = [(
            name.to_string(),
            [rows, cols],
            bf16_bytes(&weight_values(rows, cols)),
        )];
        bf16_folder(dir_name, &matrices)
    }

    fn activation_values() -> Vec<f32> {
        let mut values: Vec<f32> = (0..2 * COLS).map(fraction).collect();
        for value in &mut values[3 * QUANT_BLOCK..4 * QUANT_BLOCK] {
            *value = 0.0;
        }
        values[5 * QUANT_BLOCK + 7] = 1000.0;
        values
    }

    #[test]
    fn quantized_activation_equals_the_host_rounding() {
        let x = activation_values();
        let gpu = Gpu::start().expect("start the GPU");
        let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("upload x");
        let mut q = gpu.quantized(x.len());
        gpu.quantize(&x_dev, &mut q);
        let words = q
            .words
            .to_host_vec(&gpu.stream)
            .expect("copy the quantized input back");
        let (codes, scales) = host_quantize(&x);
        let code_words = x.len() / 4;
        let card_codes: Vec<i8> = words[..code_words]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .map(|byte| byte as i8)
            .collect();
        assert_eq!(card_codes, codes, "the codes");
        assert_eq!(
            words[code_words..code_words + scales.len()].to_vec(),
            bits_of(&scales),
            "the scales"
        );
    }

    #[test]
    fn dense_multiply_stays_within_the_rounding_of_the_int8_multiply() {
        let (weights, dir) = weight_matrix("local-llm-gpu-dense-rounding", NAME, ROWS, COLS);
        let mut gpu = Gpu::start().expect("start the GPU");
        gpu.upload_matrices(&weights, true, true)
            .expect("upload the matrices in 8 bits");
        let card_values = bf16_bytes_to_f32(&bf16_bytes(&weight_values(ROWS, COLS)));
        let weight = quantize_int8_rows(&card_values, COLS);
        for columns in [1, 3, 8] {
            let x: Vec<f32> = (0..columns * COLS)
                .map(|index| fraction(index + 3))
                .collect();
            let (x_codes, x_scales) = host_quantize(&x);
            let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("upload x");
            let mut q = gpu.quantized(x.len());
            gpu.quantize(&x_dev, &mut q);
            let mut y =
                DeviceBuffer::<f32>::zeroed(&gpu.stream, ROWS * columns).expect("allocate y");
            gpu.multiply_dense(NAME, &q, &mut y);
            let dense = y.to_host_vec(&gpu.stream).expect("copy y back");
            let mut old =
                DeviceBuffer::<f32>::zeroed(&gpu.stream, ROWS * columns).expect("allocate y");
            gpu.multiply(NAME, &x_dev, &mut old);
            let old = old.to_host_vec(&gpu.stream).expect("copy y back");
            for column in 0..columns {
                for row in 0..ROWS {
                    let mut exact = 0.0f64;
                    let mut largest = 0.0f64;
                    let mut bound = 0.0f64;
                    for index in 0..COLS {
                        let at = column * COLS + index;
                        let block_scale = x_scales[at / QUANT_BLOCK] as f64;
                        let x_rounded = x_codes[at] as f64 * block_scale;
                        let w =
                            weight.codes[row * COLS + index] as f64 * weight.row_scales[row] as f64;
                        exact += w * x_rounded;
                        largest = largest.max((w * x_rounded).abs());
                        bound += w.abs() * block_scale / 2.0;
                    }
                    let got = dense[column * ROWS + row] as f64;
                    let slack = 1e-5 * largest + 1e-6 * exact.abs();
                    assert!(
                        (got - exact).abs() <= slack,
                        "column {column} of {columns}, row {row}: {got} against {exact}"
                    );
                    let old_got = old[column * ROWS + row] as f64;
                    assert!(
                        (got - old_got).abs() <= bound + slack,
                        "column {column} of {columns}, row {row}: {got} against {old_got}"
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    fn a_column_alone_gives_its_bits_in_a_batch_of_eight() {
        let (weights, dir) = weight_matrix("local-llm-gpu-dense-batch", NAME, ROWS, COLS);
        let mut gpu = Gpu::start().expect("start the GPU");
        gpu.upload_matrices(&weights, true, true)
            .expect("upload the matrices in 8 bits");
        let x: Vec<f32> = (0..8 * COLS).map(|index| fraction(index + 5)).collect();
        let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("upload x");
        let mut q = gpu.quantized(x.len());
        gpu.quantize(&x_dev, &mut q);
        let mut batch = DeviceBuffer::<f32>::zeroed(&gpu.stream, ROWS * 8).expect("allocate y");
        gpu.multiply_dense(NAME, &q, &mut batch);
        let batch = batch.to_host_vec(&gpu.stream).expect("copy y back");
        for column in 0..8 {
            let alone_dev =
                DeviceBuffer::from_host(&gpu.stream, &x[column * COLS..(column + 1) * COLS])
                    .expect("upload one column");
            let mut alone_q = gpu.quantized(COLS);
            gpu.quantize(&alone_dev, &mut alone_q);
            let mut alone = DeviceBuffer::<f32>::zeroed(&gpu.stream, ROWS).expect("allocate y");
            gpu.multiply_dense(NAME, &alone_q, &mut alone);
            let alone = alone.to_host_vec(&gpu.stream).expect("copy y back");
            assert_eq!(
                bits_of(&batch[column * ROWS..(column + 1) * ROWS]),
                bits_of(&alone),
                "column {column} of a batch of 8"
            );
        }
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    fn a_pair_launch_gives_the_bits_of_two_launches() {
        const PAIR_ROWS_B: usize = 12;
        const COLUMNS: usize = 3;
        let a_values: Vec<f32> = (0..ROWS * COLS).map(fraction).collect();
        let b_values: Vec<f32> = (0..PAIR_ROWS_B * COLS)
            .map(|index| fraction(index + 5) / 2.0)
            .collect();
        let matrices = [
            (
                "dense.pair.a".to_string(),
                [ROWS, COLS],
                bf16_bytes(&a_values),
            ),
            (
                "dense.pair.b".to_string(),
                [PAIR_ROWS_B, COLS],
                bf16_bytes(&b_values),
            ),
        ];
        let (weights, dir) = bf16_folder("local-llm-gpu-dense-pair", &matrices);
        let mut gpu = Gpu::start().expect("start the GPU");
        gpu.upload_matrices(&weights, true, true)
            .expect("upload the matrices in 8 bits");
        let x: Vec<f32> = (0..COLUMNS * COLS)
            .map(|index| fraction(index % COLS + 11 * (index / COLS)))
            .collect();
        let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("upload x");
        let mut q = gpu.quantized(x.len());
        gpu.quantize(&x_dev, &mut q);
        let mut pair_a =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, ROWS * COLUMNS).expect("allocate y");
        let mut pair_b =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, PAIR_ROWS_B * COLUMNS).expect("allocate y");
        gpu.multiply_dense_pair("dense.pair.a", "dense.pair.b", &q, &mut pair_a, &mut pair_b);
        let mut one_a =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, ROWS * COLUMNS).expect("allocate y");
        gpu.multiply_dense("dense.pair.a", &q, &mut one_a);
        let mut one_b =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, PAIR_ROWS_B * COLUMNS).expect("allocate y");
        gpu.multiply_dense("dense.pair.b", &q, &mut one_b);
        assert_eq!(
            bits_of(&pair_a.to_host_vec(&gpu.stream).expect("copy y back")),
            bits_of(&one_a.to_host_vec(&gpu.stream).expect("copy y back")),
            "the first matrix"
        );
        assert_eq!(
            bits_of(&pair_b.to_host_vec(&gpu.stream).expect("copy y back")),
            bits_of(&one_b.to_host_vec(&gpu.stream).expect("copy y back")),
            "the second matrix"
        );
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    fn a_matrix_with_256_columns_keeps_the_old_kernel() {
        const WIDE_COLS: usize = 256;
        let wide_values: Vec<f32> = (0..ROWS * WIDE_COLS).map(fraction).collect();
        let square_values: Vec<f32> = (0..ROWS * COLS).map(fraction).collect();
        let int8_matrices = [
            (
                "dense.kind.wide".to_string(),
                [ROWS, WIDE_COLS],
                bf16_bytes(&wide_values),
            ),
            (
                "dense.kind.square".to_string(),
                [ROWS, COLS],
                bf16_bytes(&square_values),
            ),
        ];
        let (int8_weights, int8_dir) = bf16_folder("local-llm-gpu-dense-kind-8", &int8_matrices);
        let mut int8_gpu = Gpu::start().expect("start the GPU");
        int8_gpu
            .upload_matrices(&int8_weights, true, true)
            .expect("upload the matrices in 8 bits");
        assert!(!int8_gpu.is_dense("dense.kind.wide"), "256 columns");
        assert!(int8_gpu.is_dense("dense.kind.square"), "2,048 columns");
        let bf16_matrices = [(
            "dense.kind.bf16".to_string(),
            [ROWS, COLS],
            bf16_bytes(&square_values),
        )];
        let (bf16_weights, bf16_dir) = bf16_folder("local-llm-gpu-dense-kind-16", &bf16_matrices);
        let mut bf16_gpu = Gpu::start().expect("start the GPU");
        bf16_gpu
            .upload_matrices(&bf16_weights, false, true)
            .expect("upload the matrices in BF16");
        assert!(!bf16_gpu.is_dense("dense.kind.bf16"), "BF16");
        std::fs::remove_dir_all(&int8_dir).expect("remove the test folder");
        std::fs::remove_dir_all(&bf16_dir).expect("remove the test folder");
    }
}
