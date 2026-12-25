//! Bounded single-pass lexer for the pure-Rust sandboxed expression evaluator.

use crate::{error::EvalError, types::EvalLimits};

const MAX_TOKENS: usize = 16_384;

#[derive(Debug, Clone, PartialEq)]
pub(super) enum TokenKind {
    Int(i64),
    Float(f64),
    String(String),
    Ident(String),
    True,
    False,
    Null,
    Let,
    If,
    Else,
    And,
    Or,
    Not,
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    SlashSlash,
    Percent,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Eq,
    PipeGt,
    Question,
    Colon,
    Comma,
    Dot,
    Semicolon,
    Newline,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Token {
    pub(super) kind: TokenKind,
    pub(super) offset: usize,
}

pub(super) fn tokenize(source: &str, limits: &EvalLimits) -> Result<Vec<Token>, EvalError> {
    let chars: Vec<(usize, char)> = source.char_indices().collect();
    let mut cursor: usize = 0;
    let mut tokens = Vec::new();

    while let Some(&(offset, ch)) = chars.get(cursor) {
        if tokens.len() >= MAX_TOKENS {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!("expression token count exceeded limit ({MAX_TOKENS})"),
            });
        }

        match ch {
            ' ' | '\t' | '\r' => {
                cursor = cursor.saturating_add(1);
            }
            '\n' => {
                tokens.push(Token {
                    kind: TokenKind::Newline,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '#' => {
                cursor = skip_line_comment(&chars, cursor);
            }
            '/' if peek_char(&chars, cursor, 1) == Some('/')
                && peek_char(&chars, cursor, 2) == Some(' ')
                && should_treat_double_slash_as_floor_div(&tokens) =>
            {
                tokens.push(Token {
                    kind: TokenKind::SlashSlash,
                    offset,
                });
                cursor = cursor.saturating_add(2);
            }
            '/' if peek_char(&chars, cursor, 1) == Some('/') => {
                if should_treat_double_slash_as_floor_div(&tokens) {
                    tokens.push(Token {
                        kind: TokenKind::SlashSlash,
                        offset,
                    });
                    cursor = cursor.saturating_add(2);
                } else {
                    cursor = skip_line_comment(&chars, cursor);
                }
            }
            '"' | '\'' => {
                let (parsed, next_cursor) =
                    lex_string(&chars, cursor, ch, limits.expr_max_string_bytes)?;
                tokens.push(Token {
                    kind: TokenKind::String(parsed),
                    offset,
                });
                cursor = next_cursor;
            }
            digit if digit.is_ascii_digit() => {
                let (kind, next_cursor) = lex_number(&chars, cursor)?;
                tokens.push(Token { kind, offset });
                cursor = next_cursor;
            }
            ident if ident.is_ascii_alphabetic() || ident == '_' => {
                let (kind, next_cursor) = lex_identifier(&chars, cursor);
                tokens.push(Token { kind, offset });
                cursor = next_cursor;
            }
            '+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '*' => {
                if peek_char(&chars, cursor, 1) == Some('*') {
                    tokens.push(Token {
                        kind: TokenKind::StarStar,
                        offset,
                    });
                    cursor = cursor.saturating_add(2);
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Star,
                        offset,
                    });
                    cursor = cursor.saturating_add(1);
                }
            }
            '/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '%' => {
                tokens.push(Token {
                    kind: TokenKind::Percent,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '=' => {
                if peek_char(&chars, cursor, 1) == Some('=') {
                    tokens.push(Token {
                        kind: TokenKind::EqEq,
                        offset,
                    });
                    cursor = cursor.saturating_add(2);
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Eq,
                        offset,
                    });
                    cursor = cursor.saturating_add(1);
                }
            }
            '!' => {
                if peek_char(&chars, cursor, 1) == Some('=') {
                    tokens.push(Token {
                        kind: TokenKind::BangEq,
                        offset,
                    });
                    cursor = cursor.saturating_add(2);
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Not,
                        offset,
                    });
                    cursor = cursor.saturating_add(1);
                }
            }
            '<' => {
                if peek_char(&chars, cursor, 1) == Some('=') {
                    tokens.push(Token {
                        kind: TokenKind::LtEq,
                        offset,
                    });
                    cursor = cursor.saturating_add(2);
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Lt,
                        offset,
                    });
                    cursor = cursor.saturating_add(1);
                }
            }
            '>' => {
                if peek_char(&chars, cursor, 1) == Some('=') {
                    tokens.push(Token {
                        kind: TokenKind::GtEq,
                        offset,
                    });
                    cursor = cursor.saturating_add(2);
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Gt,
                        offset,
                    });
                    cursor = cursor.saturating_add(1);
                }
            }
            '&' if peek_char(&chars, cursor, 1) == Some('&') => {
                tokens.push(Token {
                    kind: TokenKind::And,
                    offset,
                });
                cursor = cursor.saturating_add(2);
            }
            '|' if peek_char(&chars, cursor, 1) == Some('|') => {
                tokens.push(Token {
                    kind: TokenKind::Or,
                    offset,
                });
                cursor = cursor.saturating_add(2);
            }
            '|' if peek_char(&chars, cursor, 1) == Some('>') => {
                tokens.push(Token {
                    kind: TokenKind::PipeGt,
                    offset,
                });
                cursor = cursor.saturating_add(2);
            }
            '?' => {
                tokens.push(Token {
                    kind: TokenKind::Question,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            ':' => {
                tokens.push(Token {
                    kind: TokenKind::Colon,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            ',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '.' => {
                tokens.push(Token {
                    kind: TokenKind::Dot,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            ';' => {
                tokens.push(Token {
                    kind: TokenKind::Semicolon,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            ')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            ']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '{' => {
                tokens.push(Token {
                    kind: TokenKind::LBrace,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            '}' => {
                tokens.push(Token {
                    kind: TokenKind::RBrace,
                    offset,
                });
                cursor = cursor.saturating_add(1);
            }
            other => {
                return Err(EvalError::ExpressionError(format!(
                    "unexpected character '{other}' at byte offset {offset}"
                )));
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        offset: source.len(),
    });
    Ok(tokens)
}

fn should_treat_double_slash_as_floor_div(tokens: &[Token]) -> bool {
    matches!(
        tokens.last().map(|tok| &tok.kind),
        Some(
            TokenKind::Int(_)
                | TokenKind::Float(_)
                | TokenKind::Ident(_)
                | TokenKind::RParen
                | TokenKind::RBracket
        )
    )
}

fn peek_char(chars: &[(usize, char)], cursor: usize, delta: usize) -> Option<char> {
    chars
        .get(cursor.saturating_add(delta))
        .map(|(_, character)| *character)
}

fn skip_line_comment(chars: &[(usize, char)], start: usize) -> usize {
    let mut cursor = start;
    while let Some(&(_, ch)) = chars.get(cursor) {
        if ch == '\n' {
            break;
        }
        cursor = cursor.saturating_add(1);
    }
    cursor
}

fn lex_string(
    chars: &[(usize, char)],
    start: usize,
    quote: char,
    max_bytes: usize,
) -> Result<(String, usize), EvalError> {
    let mut cursor = start.saturating_add(1);
    let mut out = String::new();

    while let Some(&(offset, ch)) = chars.get(cursor) {
        if ch == quote {
            return Ok((out, cursor.saturating_add(1)));
        }
        if ch == '\\' {
            cursor = cursor.saturating_add(1);
            let Some(&(_, esc)) = chars.get(cursor) else {
                return Err(EvalError::ExpressionError(format!(
                    "unterminated string escape at byte offset {offset}"
                )));
            };
            let decoded = match esc {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '\\' => '\\',
                '"' => '"',
                '\'' => '\'',
                '0' => '\0',
                'u' => {
                    let (unicode_ch, after_unicode) = lex_unicode_escape(chars, cursor, offset)?;
                    cursor = after_unicode;
                    out.push(unicode_ch);
                    if out.len() > max_bytes {
                        return Err(EvalError::ResourceLimitExceeded {
                            reason: format!("string literal exceeds max {max_bytes} bytes"),
                        });
                    }
                    continue;
                }
                other => {
                    return Err(EvalError::ExpressionError(format!(
                        "unsupported string escape '\\{other}' at byte offset {offset}"
                    )));
                }
            };
            out.push(decoded);
            cursor = cursor.saturating_add(1);
        } else {
            out.push(ch);
            cursor = cursor.saturating_add(1);
        }
        if out.len() > max_bytes {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!("string literal exceeds max {max_bytes} bytes"),
            });
        }
    }

    Err(EvalError::ExpressionError(
        "unterminated string literal".to_owned(),
    ))
}

fn lex_unicode_escape(
    chars: &[(usize, char)],
    u_pos: usize,
    escape_offset: usize,
) -> Result<(char, usize), EvalError> {
    let mut hex = String::with_capacity(4);
    for step in 1..=4 {
        let Some(digit) = peek_char(chars, u_pos, step) else {
            return Err(EvalError::ExpressionError(format!(
                "incomplete \\uXXXX escape at byte offset {escape_offset}"
            )));
        };
        if !digit.is_ascii_hexdigit() {
            return Err(EvalError::ExpressionError(format!(
                "invalid hex digit '{digit}' in \\uXXXX escape at byte offset {escape_offset}"
            )));
        }
        hex.push(digit);
    }
    let code = u32::from_str_radix(&hex, 16).map_err(|_| {
        EvalError::ExpressionError(format!(
            "invalid unicode escape '\\u{hex}' at byte offset {escape_offset}"
        ))
    })?;
    let character = char::from_u32(code).ok_or_else(|| {
        EvalError::ExpressionError(format!(
            "invalid unicode scalar '\\u{hex}' at byte offset {escape_offset}"
        ))
    })?;
    Ok((character, u_pos.saturating_add(5)))
}

fn lex_number(chars: &[(usize, char)], start: usize) -> Result<(TokenKind, usize), EvalError> {
    let mut cursor = start;
    let mut raw = String::new();

    if peek_char(chars, cursor, 0) == Some('0')
        && matches!(peek_char(chars, cursor, 1), Some('x' | 'X'))
    {
        cursor = cursor.saturating_add(2);
        while let Some(&(_, ch)) = chars.get(cursor) {
            if ch.is_ascii_hexdigit() {
                raw.push(ch);
                cursor = cursor.saturating_add(1);
            } else if ch == '_' {
                cursor = cursor.saturating_add(1);
            } else {
                break;
            }
        }
        if raw.is_empty() {
            return Err(EvalError::ExpressionError(
                "invalid hexadecimal integer literal".to_owned(),
            ));
        }
        let parsed = i64::from_str_radix(&raw, 16).map_err(|_| {
            EvalError::ExpressionError(format!("hexadecimal literal '0x{raw}' out of range"))
        })?;
        return Ok((TokenKind::Int(parsed), cursor));
    }

    let mut is_float = false;
    while let Some(&(_, ch)) = chars.get(cursor) {
        if ch.is_ascii_digit() {
            raw.push(ch);
            cursor = cursor.saturating_add(1);
        } else if ch == '_' {
            cursor = cursor.saturating_add(1);
        } else if ch == '.'
            && !is_float
            && peek_char(chars, cursor, 1).is_some_and(|nx| nx.is_ascii_digit())
        {
            is_float = true;
            raw.push('.');
            cursor = cursor.saturating_add(1);
        } else if matches!(ch, 'e' | 'E') {
            is_float = true;
            raw.push(ch);
            cursor = cursor.saturating_add(1);
            if matches!(peek_char(chars, cursor, 0), Some('+' | '-')) {
                if let Some(&(_, sign)) = chars.get(cursor) {
                    raw.push(sign);
                    cursor = cursor.saturating_add(1);
                }
            }
        } else {
            break;
        }
    }

    if is_float {
        let parsed = raw.parse::<f64>().map_err(|_| {
            EvalError::ExpressionError(format!("invalid floating point literal '{raw}'"))
        })?;
        if !parsed.is_finite() {
            return Err(EvalError::ExpressionError(format!(
                "floating point literal '{raw}' overflowed"
            )));
        }
        Ok((TokenKind::Float(parsed), cursor))
    } else {
        let parsed = raw.parse::<i64>().map_err(|_| {
            EvalError::ExpressionError(format!("integer literal '{raw}' out of range"))
        })?;
        Ok((TokenKind::Int(parsed), cursor))
    }
}

fn lex_identifier(chars: &[(usize, char)], start: usize) -> (TokenKind, usize) {
    let mut cursor = start;
    let mut text = String::new();
    while let Some(&(_, ch)) = chars.get(cursor) {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            text.push(ch);
            cursor = cursor.saturating_add(1);
        } else {
            break;
        }
    }
    let kind = match text.as_str() {
        "true" | "True" => TokenKind::True,
        "false" | "False" => TokenKind::False,
        "null" | "None" => TokenKind::Null,
        "let" => TokenKind::Let,
        "if" => TokenKind::If,
        "else" => TokenKind::Else,
        "and" => TokenKind::And,
        "or" => TokenKind::Or,
        "not" => TokenKind::Not,
        _ => TokenKind::Ident(text),
    };
    (kind, cursor)
}
