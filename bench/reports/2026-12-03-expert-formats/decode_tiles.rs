// CPU cross-check using the published gr8 decoder, with packed tiles on stdin.
use g6load::{codebook::Codebook, exlr8::decode_tile_cb};
use std::io::{self, Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("expected WIDTH CODEBOOK".into());
    }
    let width: usize = args[0].parse()?;
    let codebook = Codebook::from_name(&args[1]).ok_or("unsupported codebook")?;
    if !(2..=4).contains(&width) {
        return Err("invalid width".into());
    }
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw)?;
    if raw.is_empty() || raw.len() % (width * 32) != 0 {
        return Err("invalid tile data".into());
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for block in raw.chunks_exact(width * 32) {
        let mut values = [0.0; 256];
        decode_tile_cb(block, width, codebook, &mut values);
        for value in values {
            out.write_all(&value.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
