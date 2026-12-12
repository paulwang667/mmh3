//! Read-only GGUF files, including multi-shard checkpoints.
//!
//! GGUF starts with a magic word and a version, followed by metadata (a count and typed key/value
//! pairs) and then tensor descriptors. The data section begins at an alignment recorded in the
//! header. We only need three things from a checkpoint: the value of a few metadata keys, the
//! offset and shape of each tensor, and a way to read a tensor's bytes without mapping the whole
//! file into a 16 GB Mac's address space.
//!
//! Layout constants and value types follow `gguf-py/gguf/gguf_reader.py` in llama.cpp. Tensor
//! type numbers follow `ggml/include/ggml.h` (`GGML_TYPE_*`).

use crate::dequant::Quant;
use mmh3_core::direct_file::DirectFile;
use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

/// Magic word at the start of every GGUF file.
const MAGIC: &[u8; 4] = b"GGUF";
/// Version this reader understands (llama.cpp's current version).
const VERSION: u32 = 3;

/// GGUF metadata value types we can decode. Other types are skipped without reading their value.
#[derive(Clone, Debug)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    /// An array of numbers, kept as raw elements for the few numeric keys we need.
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayU64(Vec<u64>),
    ArrayF32(Vec<f32>),
    ArrayString(Vec<String>),
}

// GGUF metadata values need not be `Eq`: they hold `f32`.
impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::I8(a), Self::I8(b)) => a == b,
            (Self::U16(a), Self::U16(b)) => a == b,
            (Self::I16(a), Self::I16(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => a.to_bits() == b.to_bits(),
            (Self::F64(a), Self::F64(b)) => a.to_bits() == b.to_bits(),
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::String(a), Self::String(b)) => a == b,
            (Self::ArrayU32(a), Self::ArrayU32(b)) => a == b,
            (Self::ArrayI32(a), Self::ArrayI32(b)) => a == b,
            (Self::ArrayU64(a), Self::ArrayU64(b)) => a == b,
            (Self::ArrayF32(a), Self::ArrayF32(b)) =>
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            (Self::ArrayString(a), Self::ArrayString(b)) => a == b,
            _ => false,
        }
    }
}

impl Value {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U8(v) => Some(*v as u32),
            Self::I8(v) => Some(*v as u32),
            Self::U16(v) => Some(*v as u32),
            Self::I16(v) => Some(*v as u32),
            Self::U32(v) => Some(*v),
            Self::I32(v) => Some(*v as u32),
            Self::U64(v) => Some(*v as u32),
            Self::I64(v) => Some(*v as u32),
            Self::Bool(v) => Some(*v as u32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }

    /// Integer array elements (u32/i32/u64) for configuration vectors.
    pub fn as_u64_array(&self) -> Option<Vec<u64>> {
        match self {
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayI32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayU64(v) => Some(v.clone()),
            _ => None,
        }
    }

    pub fn as_bool_array(&self) -> Option<Vec<bool>> {
        match self {
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x != 0).collect()),
            Self::ArrayU64(v) => Some(v.iter().map(|&x| x != 0).collect()),
            _ => None,
        }
    }
}

/// GGML tensor element types used by quantized MoE checkpoints (from `ggml.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2Xxs = 16,
    IQ2Xs = 17,
    IQ3Xxs = 18,
    IQ1S = 19,
    IQ4Nl = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4Xs = 23,
    IQ1M = 29,
    Bf16 = 30,
}

impl GgmlType {
    fn from_u32(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2Xxs,
            17 => Self::IQ2Xs,
            18 => Self::IQ3Xxs,
            19 => Self::IQ1S,
            20 => Self::IQ4Nl,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4Xs,
            29 => Self::IQ1M,
            30 => Self::Bf16,
            _ => return None,
        })
    }

    /// The crate's quantization for a supported type.
    pub fn quant(self) -> Option<Quant> {
        match self {
            Self::Q4K => Some(Quant::Q4K),
            Self::Q5K => Some(Quant::Q5K),
            Self::Q6K => Some(Quant::Q6K),
            Self::Q8_0 => Some(Quant::Q8_0),
            Self::IQ4Nl => Some(Quant::IQ4Nl),
            Self::F16 => Some(Quant::F16),
            Self::F32 => Some(Quant::F32),
            Self::Bf16 => Some(Quant::Bf16),
            _ => None,
        }
    }

    /// Whether a row of `count` values is stored in whole K-quant blocks.
    pub fn is_k_quant(self) -> bool {
        matches!(self, Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K)
    }
}

/// A tensor descriptor from one shard's GGUF header.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: GgmlType,
    /// Dimensions in GGUF order: `[ne0, ne1, ...]`. For expert matrices this is
    /// `[rows, columns, experts]`, so the last dimension is the expert index.
    pub shape: Vec<u64>,
    /// Byte offset from the start of the containing shard's data section.
    pub offset: u64,
    /// Number of bytes the tensor occupies in the file.
    pub bytes: usize,
    /// Shard that holds this tensor (0-based).
    pub shard: usize,
}

impl TensorInfo {
    /// Number of elements, the product of the dimensions.
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }

    /// Rows of the matrix, or `1` for a vector. GGUF stores `ne0` as the fastest-varying
    /// dimension, so a matrix `[ne0, ne1]` has `ne1` rows of `ne0` values.
    pub fn rows(&self) -> u64 {
        self.shape.get(1).copied().unwrap_or(1)
    }

    /// Number of experts packed into the third dimension, or `1` when it is absent.
    pub fn experts(&self) -> u64 {
        self.shape.get(2).copied().unwrap_or(1)
    }

    /// Bytes of one expert's slice of a packed expert tensor.
    pub fn expert_bytes(&self, expert: usize) -> Result<std::ops::Range<usize>, String> {
        let count = self.elements();
        let experts = self.experts();
        if experts == 0 || count % experts != 0 {
            return Err(format!("{}: experts do not divide the elements", self.name));
        }
        let per_expert = count / experts;
        let bytes = bytes_for(self.dtype, per_expert)?;
        let start = expert.checked_mul(bytes).ok_or("expert offset overflows")?;
        Ok(start..start + bytes)
    }
}

/// Byte size of `count` values of `dtype`, when the block layout is known.
pub fn bytes_for(dtype: GgmlType, count: u64) -> Result<usize, String> {
    use crate::dequant::{QK_K, Q4_K_BYTES, Q6_K_BYTES};
    let count = usize::try_from(count).map_err(|_| "the tensor is too large for this host")?;
    let bytes = match dtype {
        GgmlType::F32 => count * 4,
        GgmlType::Bf16 | GgmlType::F16 => count * 2,
        GgmlType::Q4K if count % QK_K == 0 => count / QK_K * Q4_K_BYTES,
        GgmlType::Q6K if count % QK_K == 0 => count / QK_K * Q6_K_BYTES,
        GgmlType::Q4_0 if count % 32 == 0 => count / 32 * 18,
        GgmlType::Q4_1 if count % 32 == 0 => count / 32 * 20,
        GgmlType::Q5_0 if count % 32 == 0 => count / 32 * 28,
        GgmlType::Q5_1 if count % 32 == 0 => count / 32 * 32,
        GgmlType::Q8_0 if count % 32 == 0 => count / 32 * 34,
        GgmlType::Q8_1 if count % 32 == 0 => count / 32 * 40,
        // K-quants: exact block sizes from ggml-common.h.
        GgmlType::Q2K if count % QK_K == 0 => count / QK_K * 84,
        GgmlType::Q3K if count % QK_K == 0 => count / QK_K * 106,
        GgmlType::Q5K if count % QK_K == 0 => count / QK_K * 176,
        GgmlType::Q8K if count % QK_K == 0 => count / QK_K * 292,
        // I-quants: fixed block sizes (IQ1_M is a special variable-radix format, not used here).
        GgmlType::IQ4Nl if count % 32 == 0 => count / 32 * 18,
        GgmlType::IQ2Xxs if count % 256 == 0 => count / 256 * 27,
        GgmlType::IQ2Xs if count % 256 == 0 => count / 256 * 35,
        GgmlType::IQ3Xxs if count % 256 == 0 => count / 256 * 43,
        GgmlType::IQ1S if count % 256 == 0 => count / 256 * 46,
        GgmlType::IQ3S if count % 256 == 0 => count / 256 * 53,
        GgmlType::IQ2S if count % 256 == 0 => count / 256 * 47,
        GgmlType::IQ4Xs if count % 256 == 0 => count / 256 * 64,
        _ => return Err(format!("unsupported GGML type {dtype:?}")),
    };
    Ok(bytes)
}

/// A cursor over a GGUF header, which is read into memory once (a few hundred KiB).
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

#[allow(dead_code)] // A complete GGUF reader; not every metadata type is needed for MoE.
impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn take(&mut self, bytes: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(bytes).ok_or("header offset overflow")?;
        let slice = self.data.get(self.at..end).ok_or("the GGUF header is truncated")?;
        self.at = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn i64(&mut self) -> Result<i64, String> {
        Ok(self.u64()? as i64)
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn str(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|error| format!("invalid UTF-8 in header: {error}"))
    }

    fn value(&mut self, kind: u32) -> Result<Value, String> {
        Ok(match kind {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::String(self.str()?),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => {
                let bytes = self.take(8)?;
                Value::F64(f64::from_le_bytes(bytes.try_into().unwrap()))
            }
            9 => {
                // GGUF stores an array as: element type (u32), count (u64), then elements.
                let element_type = self.u32()?;
                let count = self.u64()? as usize;
                if count > 16 << 20 {
                    return Err("an implausibly large GGUF array".into());
                }
                self.array(element_type, count)?
            }
            other => return Err(format!("unsupported GGUF metadata type {other}")),
        })
    }

    /// Read an array of `count` elements of `kind`. Also used by `skip` so the two never desync.
    fn array(&mut self, kind: u32, count: usize) -> Result<Value, String> {
        if count > 16 << 20 {
            return Err("an implausibly large GGUF array".into());
        }
        Ok(match kind {
            0 => Value::ArrayU32((0..count).map(|_| self.u8().map(u32::from)).collect::<Result<_, _>>()?),
            1 => Value::ArrayI32((0..count).map(|_| self.u8().map(|v| v as i8 as i32)).collect::<Result<_, _>>()?),
            2 | 3 => Value::ArrayU32((0..count).map(|_| self.u16().map(u32::from)).collect::<Result<_, _>>()?),
            4 => Value::ArrayU32((0..count).map(|_| self.u32()).collect::<Result<_, _>>()?),
            5 => Value::ArrayI32((0..count).map(|_| self.u32().map(|v| v as i32)).collect::<Result<_, _>>()?),
            6 => Value::ArrayF32((0..count).map(|_| self.f32()).collect::<Result<_, _>>()?),
            7 => Value::ArrayU32((0..count).map(|_| self.u8().map(|v| u32::from(v != 0))).collect::<Result<_, _>>()?),
            10 => Value::ArrayU64((0..count).map(|_| self.u64()).collect::<Result<_, _>>()?),
            11 => Value::ArrayI32((0..count).map(|_| self.i64().map(|v| v as i32)).collect::<Result<_, _>>()?),
            12 => Value::ArrayF32((0..count).map(|_| {
                let bytes = self.take(8)?;
                Ok(f64::from_le_bytes(bytes.try_into().unwrap()) as f32)
            }).collect::<Result<_, String>>()?),
            8 => Value::ArrayString((0..count).map(|_| self.str()).collect::<Result<_, _>>()?),
            other => return Err(format!("unsupported GGUF array element type {other}")),
        })
    }

    /// Skip a value without keeping it. Used for metadata we do not care about.
    fn skip(&mut self, kind: u32) -> Result<(), String> {
        match kind {
            0 | 1 | 7 => { self.take(1)?; }
            2 | 3 => { self.take(2)?; }
            4 | 5 | 6 => { self.take(4)?; }
            10 | 11 | 12 => { self.take(8)?; }
            8 => { let len = self.u64()? as usize; self.take(len)?; }
            9 => {
                let element = self.u32()?;
                let count = self.u64()? as usize;
                self.array(element, count)?;
            }
            other => return Err(format!("unsupported GGUF metadata type {other}")),
        }
        Ok(())
    }
}

/// Metadata and tensor table of one shard of a GGUF checkpoint.
pub struct GgufFile {
    pub metadata: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    /// Offset of the first tensor's bytes from the start of the file.
    pub data_offset: u64,
    /// Path of this shard, when it was opened from disk.
    pub path: Option<PathBuf>,
    file: DirectFile,
}

impl GgufFile {
    /// Open `path` and parse its header. Only the header prefix is read; tensor data is never
    /// mapped or buffered wholesale (a shard can be tens of GiB on a 16 GiB machine).
    pub fn open(path: &Path) -> Result<Self, String> {
        const HEADER_LIMIT: u64 = 64 << 20; // tokenizer arrays make shard 0's header ~11 MiB
        let file = DirectFile::open(path).map_err(|error| format!("opening {}: {error}", path.display()))?;
        let size = std::fs::metadata(path)
            .map_err(|error| format!("stat {}: {error}", path.display()))?
            .len();
        let mut header = vec![0u8; size.min(HEADER_LIMIT) as usize];
        let read = file.read_at(0, &mut header)
            .map_err(|error| format!("reading the header of {}: {error}", path.display()))?;
        header.truncate(read);
        let mut this = Self::parse(file, &header)?;
        this.path = Some(path.to_path_buf());
        Ok(this)
    }

    fn parse(file: DirectFile, header: &[u8]) -> Result<Self, String> {
        let mut cursor = Cursor::new(header);
        if cursor.take(4)? != MAGIC {
            return Err("not a GGUF file".into());
        }
        let version = cursor.u32()?;
        if version != VERSION {
            return Err(format!("GGUF version {version}, expected {VERSION}"));
        }
        // GGUF header order is: magic, version, tensor_count, kv_count.
        let tensor_count = cursor.u64()? as usize;
        let metadata_count = cursor.u64()? as usize;
        let mut metadata = HashMap::with_capacity(metadata_count.min(4096));
        for _ in 0..metadata_count {
            let name = cursor.str()?;
            let kind = cursor.u32()?;
            let value = cursor.value(kind)?;
            metadata.insert(name, value);
        }
        let mut tensors = HashMap::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = cursor.str()?;
            let dimensions = cursor.u32()? as usize;
            let mut shape = Vec::with_capacity(dimensions);
            for _ in 0..dimensions {
                shape.push(cursor.u64()?);
            }
            let dtype = GgmlType::from_u32(cursor.u32()?)
                .ok_or_else(|| format!("{name}: an unknown GGML type"))?;
            let offset = cursor.u64()?;
            let bytes = bytes_for(dtype, shape.iter().product())?;
            tensors.insert(
                name.clone(),
                TensorInfo { name, dtype, shape, offset, bytes, shard: 0 },
            );
        }
        let alignment = metadata
            .get("general.alignment")
            .and_then(Value::as_u32)
            .unwrap_or(32) as usize;
        let data_offset = cursor.at.div_ceil(alignment) * alignment;
        Ok(Self { metadata, tensors, data_offset: data_offset as u64, path: None, file })
    }

    /// Read one tensor's bytes. `info` must come from this shard.
    pub fn read_tensor(&self, info: &TensorInfo) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0u8; info.bytes];
        let read = self.file.read_at(self.data_offset + info.offset, &mut bytes)?;
        if read != bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("{}: the tensor is shorter than its header says", info.name),
            ));
        }
        Ok(bytes)
    }

    /// Read one expert's slice of a packed expert tensor directly from the file.
    pub fn read_expert(&self, info: &TensorInfo, expert: usize) -> Result<Vec<u8>, String> {
        let range = info.expert_bytes(expert)?;
        let mut bytes = vec![0u8; range.len()];
        let read = self
            .file
            .read_at(self.data_offset + info.offset + range.start as u64, &mut bytes)
            .map_err(|error| format!("{}: reading expert {expert}: {error}", info.name))?;
        if read != bytes.len() {
            return Err(format!("{}: expert {expert} is shorter than its header says", info.name));
        }
        Ok(bytes)
    }

    /// Metadata value as a `u32`, for the model config keys.
    pub fn number(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(Value::as_u32)
    }

    /// Metadata string.
    pub fn text(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(Value::as_str)
    }

    /// Find a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }
}

/// A set of GGUF shards exposing one unified tensor table. Each shard keeps its own `DirectFile`
/// open, so tensors are read with a single seek+read from the right file.
pub struct GgufSet {
    pub metadata: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    shards: Vec<GgufFile>,
}

impl GgufSet {
    /// Open a single GGUF file as a one-shard set.
    pub fn open(path: &Path) -> Result<Self, String> {
        let shard = GgufFile::open(path)?;
        let metadata = shard.metadata.clone();
        let tensors = shard.tensors.clone();
        Ok(Self { metadata, tensors, shards: vec![shard] })
    }

    /// Open a multi-shard checkpoint. `first` is the shard numbered 0; its `split.count` metadata
    /// gives the number of shards and the remaining paths are discovered by replacing the shard
    /// number in the filename. All shards must report the same `split.count`.
    pub fn open_split(first: &Path) -> Result<Self, String> {
        let head = GgufFile::open(first)?;
        let count = head.number("split.count").unwrap_or(1) as usize;
        if count == 0 || count > 64 {
            return Err(format!("implausible split.count {count}"));
        }
        let name = first.file_name().and_then(|s| s.to_str()).ok_or("non-UTF-8 shard name")?;
        let template = name.replace("00001", "{:05}").replace("0001", "{:04}").replace("001", "{:03}");
        if template == name {
            return Err(format!("cannot find shard numbers in {}", first.display()));
        }
        let mut shards = Vec::with_capacity(count);
        for index in 0..count {
            let path = if index == 0 {
                first.to_path_buf()
            } else {
                first.with_file_name(template.replace("{:05}", &format!("{:05}", index + 1))
                    .replace("{:04}", &format!("{:04}", index + 1))
                    .replace("{:03}", &format!("{:03}", index + 1)))
            };
            let shard = GgufFile::open(&path)?;
            if shard.number("split.count").unwrap_or(1) as usize != count {
                return Err(format!("{}: inconsistent split.count", path.display()));
            }
            shards.push(shard);
        }
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();
        for (index, shard) in shards.iter().enumerate() {
            // The first shard carries the authoritative model metadata.
            if index == 0 {
                metadata = shard.metadata.clone();
            }
            for (name, info) in &shard.tensors {
                let mut info = info.clone();
                if info.shard != 0 {
                    return Err(format!("{name}: shard index already assigned"));
                }
                info.shard = index;
                if tensors.insert(name.clone(), info).is_some() {
                    return Err(format!("duplicate tensor {name} across shards"));
                }
            }
        }
        Ok(Self { metadata, tensors, shards })
    }

    /// Read a tensor from whichever shard holds it.
    pub fn read_tensor(&self, info: &TensorInfo) -> io::Result<Vec<u8>> {
        self.shards.get(info.shard)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "tensor refers to a missing shard"))?
            .read_tensor(info)
    }

    /// Read one expert's slice from its shard.
    pub fn read_expert(&self, info: &TensorInfo, expert: usize) -> Result<Vec<u8>, String> {
        self.shards.get(info.shard)
            .ok_or_else(|| "tensor refers to a missing shard".to_owned())?
            .read_expert(info, expert)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Path of shard `index` on disk, when it was opened from a file.
    /// Used by on-demand readers (e.g. the PLE n-gram embedding table) that
    /// must not buffer an entire multi-gigabyte tensor into RAM.
    pub fn shard_path(&self, index: usize) -> Option<&Path> {
        self.shards.get(index)?.path.as_deref()
    }

    /// Byte offset of the data section of shard `index` from the start of the file.
    /// Returns 0 for an out-of-range index rather than panicking, so callers
    /// can check `shard_path` first and propagate a descriptive error.
    pub fn shard_data_offset(&self, index: usize) -> u64 {
        self.shards.get(index).map(|shard| shard.data_offset).unwrap_or(0)
    }

    pub fn number(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(Value::as_u32)
    }

    pub fn text(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(Value::as_str)
    }

    pub fn array(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gguf(metadata: &[(&str, u32)], tensors: &[(&str, GgmlType, &[u64])]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (name, value) in metadata {
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&4u32.to_le_bytes()); // type U32
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for (name, dtype, shape) in tensors {
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for dimension in *shape {
                bytes.extend_from_slice(&dimension.to_le_bytes());
            }
            bytes.extend_from_slice(&(*dtype as u32).to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes()); // offset
        }
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes
    }

    #[test]
    fn parses_metadata_and_tensor_shapes() {
        let bytes = gguf(
            &[("qwen3.block_count", 48), ("qwen3.expert_count", 128)],
            &[
                ("blk.0.ffn_gate_exps.weight", GgmlType::Q4K, &[2048, 768, 128]),
                ("output.weight", GgmlType::F16, &[2048, 151936]),
            ],
        );
        let file = GgufFile::parse(DirectFile::open(std::path::Path::new("/dev/null")).unwrap(), &bytes).unwrap();
        assert_eq!(file.number("qwen3.block_count"), Some(48));
        assert_eq!(file.number("qwen3.expert_count"), Some(128));
        let expert = file.tensor("blk.0.ffn_gate_exps.weight").unwrap();
        assert_eq!(expert.shape, vec![2048, 768, 128]);
        assert_eq!(expert.experts(), 128);
        assert_eq!(expert.expert_bytes(0).unwrap(), 0..2048 * 768 / 256 * 144);
        let head = file.tensor("output.weight").unwrap();
        assert_eq!(head.bytes, 2048 * 151936 * 2);
        assert_eq!(file.data_offset, (32 * ((bytes.len() + 31) / 32)) as u64);
    }

    #[test]
    fn rejects_a_non_gguf_file() {
        let bytes = vec![0u8; 64];
        assert!(GgufFile::parse(DirectFile::open(std::path::Path::new("/dev/null")).unwrap(), &bytes).is_err());
    }

    #[test]
    fn ggml_type_codes_match_ggml_h() {
        assert_eq!(GgmlType::IQ1S as u32, 19);
        assert_eq!(GgmlType::IQ4Nl as u32, 20);
        assert_eq!(GgmlType::IQ3S as u32, 21);
        assert_eq!(GgmlType::IQ2S as u32, 22);
        assert_eq!(GgmlType::IQ1M as u32, 29);
        assert_eq!(GgmlType::Bf16 as u32, 30);
    }
}
