//! Minimal zero-dependency RFC-8259 JSON parser for `.fln` metadata headers.

use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        if let JsonVal::Obj(m) = self {
            Some(m)
        } else {
            None
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        if let JsonVal::Arr(a) = self {
            Some(a)
        } else {
            None
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        if let JsonVal::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        if let JsonVal::Num(n) = self {
            Some(*n)
        } else {
            None
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|v| v as usize)
    }

    pub fn as_bool(&self) -> Option<bool> {
        if let JsonVal::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Result<u8, String> {
        self.skip_ws();
        self.src
            .get(self.pos)
            .copied()
            .ok_or_else(|| "Unexpected EOF in JSON".to_string())
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        let b = self.peek()?;
        match b {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => {
                if self.src.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err("Invalid literal starting with 't'".to_string())
                }
            }
            b'f' => {
                if self.src.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err("Invalid literal starting with 'f'".to_string())
                }
            }
            b'n' => {
                if self.src.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err("Invalid literal starting with 'n'".to_string())
                }
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(format!("Unexpected byte 0x{b:02X} at pos {}", self.pos)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.src.get(self.pos) != Some(&b'"') {
            return Err("Expected '\"'".to_string());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .src
                    .get(self.pos)
                    .ok_or_else(|| "Unterminated escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex_bytes = self
                            .src
                            .get(self.pos..self.pos + 4)
                            .ok_or_else(|| "Short \\uXXXX escape".to_string())?;
                        let hex_str = core::str::from_utf8(hex_bytes)
                            .map_err(|_| "Invalid UTF-8 in \\uXXXX")?;
                        let cp = u32::from_str_radix(hex_str, 16)
                            .map_err(|_| "Invalid hex in \\uXXXX")?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                    _ => return Err(format!("Unknown escape \\{}", esc as char)),
                }
            } else {
                let start = self.pos;
                self.pos += 1;
                while self.pos < self.src.len()
                    && self.src[self.pos] != b'"'
                    && self.src[self.pos] != b'\\'
                {
                    self.pos += 1;
                }
                let s = core::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| "Invalid UTF-8 in JSON string".to_string())?;
                out.push_str(s);
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E' => self.pos += 1,
                _ => break,
            }
        }
        let s = core::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| "Invalid number UTF-8".to_string())?;
        let val: f64 = s
            .parse()
            .map_err(|_| format!("Invalid JSON number '{s}'"))?;
        Ok(JsonVal::Num(val))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut items = Vec::new();
        if self.peek()? == b']' {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            let sep = self.peek()?;
            if sep == b']' {
                self.pos += 1;
                break;
            }
            if sep != b',' {
                return Err(format!(
                    "Expected ',' or ']' in array, got '{}'",
                    sep as char
                ));
            }
            self.pos += 1;
        }
        Ok(JsonVal::Arr(items))
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = HashMap::new();
        if self.peek()? == b'}' {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let key = self.parse_str()?;
            if self.peek()? != b':' {
                return Err("Expected ':' after object key".to_string());
            }
            self.pos += 1;
            let val = self.parse_val()?;
            map.insert(key, val);
            let sep = self.peek()?;
            if sep == b'}' {
                self.pos += 1;
                break;
            }
            if sep != b',' {
                return Err(format!(
                    "Expected ',' or '}}' in object, got '{}'",
                    sep as char
                ));
            }
            self.pos += 1;
        }
        Ok(JsonVal::Obj(map))
    }
}

pub fn parse_json_bytes(bytes: &[u8]) -> Result<JsonVal, String> {
    let mut p = Parser { src: bytes, pos: 0 };
    let v = p.parse_val()?;
    p.skip_ws();
    Ok(v)
}
