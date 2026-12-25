//! Depth-bounded recursive-descent parser for the pure-Rust sandboxed expression evaluator.

use crate::{
    error::EvalError,
    expr::lexer::{Token, TokenKind},
};

#[derive(Debug, Clone)]
pub(super) enum Stmt {
    Bind { name: String, value: Expr },
    Expr(Expr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UnaryOp {
    Neg,
    Pos,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Rem,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone)]
pub(super) enum Expr {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Ident(String),
    Array(Vec<Self>),
    Object(Vec<(String, Self)>),
    Unary {
        op: UnaryOp,
        operand: Box<Self>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Self>,
        right: Box<Self>,
    },
    Conditional {
        condition: Box<Self>,
        then_branch: Box<Self>,
        else_branch: Box<Self>,
    },
    Member {
        target: Box<Self>,
        field: String,
    },
    Index {
        target: Box<Self>,
        index: Box<Self>,
    },
    Call {
        callee: String,
        args: Vec<Self>,
    },
}

pub(super) fn parse_program(tokens: &[Token], max_depth: usize) -> Result<Vec<Stmt>, EvalError> {
    let mut parser = Parser {
        tokens,
        pos: 0,
        depth: 0,
        max_depth,
    };
    parser.parse_statements()
}

struct Parser<'tokens> {
    tokens: &'tokens [Token],
    pos: usize,
    depth: usize,
    max_depth: usize,
}

impl Parser<'_> {
    fn parse_statements(&mut self) -> Result<Vec<Stmt>, EvalError> {
        let mut stmts = Vec::new();
        self.skip_separators();
        while !self.is_eof() {
            stmts.push(self.parse_statement()?);
            if matches!(self.peek_kind(), TokenKind::Semicolon | TokenKind::Newline) {
                self.skip_separators();
            } else if !self.is_eof() {
                return Err(EvalError::ExpressionError(format!(
                    "expected ';' or newline at byte offset {}",
                    self.peek_offset()
                )));
            }
        }
        if stmts.is_empty() {
            return Err(EvalError::InvalidArgument(
                "expression contains no executable statements".to_owned(),
            ));
        }
        Ok(stmts)
    }

    fn parse_statement(&mut self) -> Result<Stmt, EvalError> {
        if matches!(self.peek_kind(), TokenKind::Let) {
            self.advance();
            let name = self.expect_ident()?;
            self.expect_kind(&TokenKind::Eq)?;
            let value = self.parse_expr()?;
            return Ok(Stmt::Bind { name, value });
        }

        if let TokenKind::Ident(name) = self.peek_kind().clone() {
            if matches!(self.peek_kind_at(1), TokenKind::Eq) {
                self.advance();
                self.advance();
                let value = self.parse_expr()?;
                return Ok(Stmt::Bind { name, value });
            }
        }

        Ok(Stmt::Expr(self.parse_expr()?))
    }

    fn enter_depth(&mut self) -> Result<(), EvalError> {
        self.depth = self.depth.saturating_add(1);
        if self.depth > self.max_depth {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "expression AST nesting exceeded max depth ({})",
                    self.max_depth
                ),
            });
        }
        Ok(())
    }

    fn leave_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_expr(&mut self) -> Result<Expr, EvalError> {
        self.enter_depth()?;
        let parsed = self.parse_pipeline();
        self.leave_depth();
        parsed
    }

    fn parse_pipeline(&mut self) -> Result<Expr, EvalError> {
        let mut expr = self.parse_conditional()?;
        while matches!(self.peek_kind(), TokenKind::PipeGt) {
            self.advance();
            self.skip_newlines();
            let callee = self.expect_ident()?;
            let mut args = vec![expr];
            if matches!(self.peek_kind(), TokenKind::LParen) {
                self.advance();
                self.parse_arg_list_into(&mut args)?;
            }
            expr = Expr::Call { callee, args };
        }
        Ok(expr)
    }

    fn parse_conditional(&mut self) -> Result<Expr, EvalError> {
        if matches!(self.peek_kind(), TokenKind::If) {
            self.advance();
            let condition = self.parse_or()?;
            self.skip_newlines();
            self.expect_kind(&TokenKind::LBrace)?;
            self.skip_newlines();
            let then_branch = self.parse_expr()?;
            self.skip_newlines();
            self.expect_kind(&TokenKind::RBrace)?;
            self.skip_newlines();
            self.expect_kind(&TokenKind::Else)?;
            self.skip_newlines();
            let else_branch = if matches!(self.peek_kind(), TokenKind::If) {
                self.enter_depth()?;
                let branch = self.parse_conditional();
                self.leave_depth();
                branch?
            } else {
                self.expect_kind(&TokenKind::LBrace)?;
                self.skip_newlines();
                let branch = self.parse_expr()?;
                self.skip_newlines();
                self.expect_kind(&TokenKind::RBrace)?;
                branch
            };
            return Ok(Expr::Conditional {
                condition: Box::new(condition),
                then_branch: Box::new(then_branch),
                else_branch: Box::new(else_branch),
            });
        }

        let condition = self.parse_or()?;
        if matches!(self.peek_kind(), TokenKind::Question) {
            self.advance();
            self.skip_newlines();
            let then_branch = self.parse_expr()?;
            self.skip_newlines();
            self.expect_kind(&TokenKind::Colon)?;
            self.skip_newlines();
            let else_branch = self.parse_expr()?;
            return Ok(Expr::Conditional {
                condition: Box::new(condition),
                then_branch: Box::new(then_branch),
                else_branch: Box::new(else_branch),
            });
        }
        Ok(condition)
    }

    fn parse_or(&mut self) -> Result<Expr, EvalError> {
        let mut expr = self.parse_and()?;
        while matches!(self.peek_kind(), TokenKind::Or) {
            self.advance();
            self.skip_newlines();
            let right = self.parse_and()?;
            expr = Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_and(&mut self) -> Result<Expr, EvalError> {
        let mut expr = self.parse_equality()?;
        while matches!(self.peek_kind(), TokenKind::And) {
            self.advance();
            self.skip_newlines();
            let right = self.parse_equality()?;
            expr = Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_equality(&mut self) -> Result<Expr, EvalError> {
        let mut expr = self.parse_comparison()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::EqEq => BinaryOp::Eq,
                TokenKind::BangEq => BinaryOp::Ne,
                _ => break,
            };
            self.advance();
            self.skip_newlines();
            let right = self.parse_comparison()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_comparison(&mut self) -> Result<Expr, EvalError> {
        let mut expr = self.parse_additive()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Lt => BinaryOp::Lt,
                TokenKind::LtEq => BinaryOp::Le,
                TokenKind::Gt => BinaryOp::Gt,
                TokenKind::GtEq => BinaryOp::Ge,
                _ => break,
            };
            self.advance();
            self.skip_newlines();
            let right = self.parse_additive()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_additive(&mut self) -> Result<Expr, EvalError> {
        let mut expr = self.parse_multiplicative()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.advance();
            self.skip_newlines();
            let right = self.parse_multiplicative()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, EvalError> {
        let mut expr = self.parse_power()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                TokenKind::SlashSlash => BinaryOp::FloorDiv,
                TokenKind::Percent => BinaryOp::Rem,
                _ => break,
            };
            self.advance();
            self.skip_newlines();
            let right = self.parse_power()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_power(&mut self) -> Result<Expr, EvalError> {
        let base = self.parse_unary()?;
        if matches!(self.peek_kind(), TokenKind::StarStar) {
            self.advance();
            self.skip_newlines();
            self.enter_depth()?;
            let exponent = self.parse_power();
            self.leave_depth();
            return Ok(Expr::Binary {
                op: BinaryOp::Pow,
                left: Box::new(base),
                right: Box::new(exponent?),
            });
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<Expr, EvalError> {
        let op = match self.peek_kind() {
            TokenKind::Minus => Some(UnaryOp::Neg),
            TokenKind::Plus => Some(UnaryOp::Pos),
            TokenKind::Not => Some(UnaryOp::Not),
            _ => None,
        };
        if let Some(unary_op) = op {
            self.advance();
            self.enter_depth()?;
            let operand = self.parse_unary();
            self.leave_depth();
            return Ok(Expr::Unary {
                op: unary_op,
                operand: Box::new(operand?),
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, EvalError> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek_kind() {
                TokenKind::Dot => {
                    self.advance();
                    let field = self.expect_ident()?;
                    expr = Expr::Member {
                        target: Box::new(expr),
                        field,
                    };
                }
                TokenKind::LBracket => {
                    self.advance();
                    self.skip_newlines();
                    let index = self.parse_expr()?;
                    self.skip_newlines();
                    self.expect_kind(&TokenKind::RBracket)?;
                    expr = Expr::Index {
                        target: Box::new(expr),
                        index: Box::new(index),
                    };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, EvalError> {
        match self.peek_kind().clone() {
            TokenKind::Null => {
                self.advance();
                Ok(Expr::Null)
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr::Bool(true))
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr::Bool(false))
            }
            TokenKind::Int(val) => {
                self.advance();
                Ok(Expr::Int(val))
            }
            TokenKind::Float(val) => {
                self.advance();
                Ok(Expr::Float(val))
            }
            TokenKind::String(text) => {
                self.advance();
                Ok(Expr::String(text))
            }
            TokenKind::Ident(name) => {
                self.advance();
                if matches!(self.peek_kind(), TokenKind::LParen) {
                    self.advance();
                    let mut args = Vec::new();
                    self.parse_arg_list_into(&mut args)?;
                    Ok(Expr::Call { callee: name, args })
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            TokenKind::LParen => {
                self.advance();
                self.skip_newlines();
                let inner = self.parse_expr()?;
                self.skip_newlines();
                self.expect_kind(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::LBracket => self.parse_array_literal(),
            TokenKind::LBrace => self.parse_object_literal(),
            other => Err(EvalError::ExpressionError(format!(
                "unexpected token {other:?} at byte offset {}",
                self.peek_offset()
            ))),
        }
    }

    fn parse_arg_list_into(&mut self, args: &mut Vec<Expr>) -> Result<(), EvalError> {
        self.skip_newlines();
        if matches!(self.peek_kind(), TokenKind::RParen) {
            self.advance();
            return Ok(());
        }
        loop {
            args.push(self.parse_expr()?);
            self.skip_newlines();
            if matches!(self.peek_kind(), TokenKind::Comma) {
                self.advance();
                self.skip_newlines();
                if matches!(self.peek_kind(), TokenKind::RParen) {
                    self.advance();
                    return Ok(());
                }
            } else {
                self.expect_kind(&TokenKind::RParen)?;
                return Ok(());
            }
        }
    }

    fn parse_array_literal(&mut self) -> Result<Expr, EvalError> {
        self.expect_kind(&TokenKind::LBracket)?;
        self.skip_newlines();
        let mut items = Vec::new();
        if matches!(self.peek_kind(), TokenKind::RBracket) {
            self.advance();
            return Ok(Expr::Array(items));
        }
        loop {
            items.push(self.parse_expr()?);
            self.skip_newlines();
            if matches!(self.peek_kind(), TokenKind::Comma) {
                self.advance();
                self.skip_newlines();
                if matches!(self.peek_kind(), TokenKind::RBracket) {
                    self.advance();
                    break;
                }
            } else {
                self.expect_kind(&TokenKind::RBracket)?;
                break;
            }
        }
        Ok(Expr::Array(items))
    }

    fn parse_object_literal(&mut self) -> Result<Expr, EvalError> {
        self.expect_kind(&TokenKind::LBrace)?;
        self.skip_newlines();
        let mut entries = Vec::new();
        if matches!(self.peek_kind(), TokenKind::RBrace) {
            self.advance();
            return Ok(Expr::Object(entries));
        }
        loop {
            let key = match self.peek_kind().clone() {
                TokenKind::String(text) | TokenKind::Ident(text) => {
                    self.advance();
                    text
                }
                other => {
                    return Err(EvalError::ExpressionError(format!(
                        "expected object key string or identifier, found {other:?} at byte offset {}",
                        self.peek_offset()
                    )));
                }
            };
            self.skip_newlines();
            self.expect_kind(&TokenKind::Colon)?;
            self.skip_newlines();
            let value = self.parse_expr()?;
            entries.push((key, value));
            self.skip_newlines();
            if matches!(self.peek_kind(), TokenKind::Comma) {
                self.advance();
                self.skip_newlines();
                if matches!(self.peek_kind(), TokenKind::RBrace) {
                    self.advance();
                    break;
                }
            } else {
                self.expect_kind(&TokenKind::RBrace)?;
                break;
            }
        }
        Ok(Expr::Object(entries))
    }

    fn skip_separators(&mut self) {
        while matches!(self.peek_kind(), TokenKind::Semicolon | TokenKind::Newline) {
            self.advance();
        }
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek_kind(), TokenKind::Newline) {
            self.advance();
        }
    }

    fn is_eof(&self) -> bool {
        matches!(self.peek_kind(), TokenKind::Eof)
    }

    fn peek_kind(&self) -> &TokenKind {
        self.peek_kind_at(0)
    }

    fn peek_kind_at(&self, delta: usize) -> &TokenKind {
        self.tokens
            .get(self.pos.saturating_add(delta))
            .map_or(&TokenKind::Eof, |token| &token.kind)
    }

    fn peek_offset(&self) -> usize {
        self.tokens.get(self.pos).map_or(0, |token| token.offset)
    }

    fn advance(&mut self) {
        if self.pos < self.tokens.len() {
            self.pos = self.pos.saturating_add(1);
        }
    }

    fn expect_kind(&mut self, expected: &TokenKind) -> Result<(), EvalError> {
        if self.peek_kind() == expected {
            self.advance();
            Ok(())
        } else {
            Err(EvalError::ExpressionError(format!(
                "expected {expected:?}, found {:?} at byte offset {}",
                self.peek_kind(),
                self.peek_offset()
            )))
        }
    }

    fn expect_ident(&mut self) -> Result<String, EvalError> {
        if let TokenKind::Ident(name) = self.peek_kind().clone() {
            self.advance();
            Ok(name)
        } else {
            Err(EvalError::ExpressionError(format!(
                "expected identifier, found {:?} at byte offset {}",
                self.peek_kind(),
                self.peek_offset()
            )))
        }
    }
}
