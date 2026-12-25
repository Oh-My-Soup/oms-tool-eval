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

impl Expr {
    fn has_non_null_children(&self) -> bool {
        match self {
            Self::Null
            | Self::Bool(_)
            | Self::Int(_)
            | Self::Float(_)
            | Self::String(_)
            | Self::Ident(_) => false,
            Self::Array(items) | Self::Call { args: items, .. } => !items.is_empty(),
            Self::Object(entries) => !entries.is_empty(),
            Self::Unary { operand, .. }
            | Self::Member {
                target: operand, ..
            } => !matches!(operand.as_ref(), Self::Null),
            Self::Binary { left, right, .. }
            | Self::Index {
                target: left,
                index: right,
            } => !matches!(left.as_ref(), Self::Null) || !matches!(right.as_ref(), Self::Null),
            Self::Conditional {
                condition,
                then_branch,
                else_branch,
            } => {
                !matches!(condition.as_ref(), Self::Null)
                    || !matches!(then_branch.as_ref(), Self::Null)
                    || !matches!(else_branch.as_ref(), Self::Null)
            }
        }
    }

    fn take_children(&mut self, stack: &mut Vec<Self>) {
        let mut push_non_null = |child: Self| {
            if !matches!(child, Self::Null) {
                stack.push(child);
            }
        };
        match self {
            Self::Null
            | Self::Bool(_)
            | Self::Int(_)
            | Self::Float(_)
            | Self::String(_)
            | Self::Ident(_) => {}
            Self::Array(items) | Self::Call { args: items, .. } => {
                stack.append(items);
            }
            Self::Object(entries) => {
                for (_key, value) in entries.drain(..) {
                    push_non_null(value);
                }
            }
            Self::Unary { operand, .. }
            | Self::Member {
                target: operand, ..
            } => {
                push_non_null(std::mem::replace(operand.as_mut(), Self::Null));
            }
            Self::Binary { left, right, .. }
            | Self::Index {
                target: left,
                index: right,
            } => {
                push_non_null(std::mem::replace(left.as_mut(), Self::Null));
                push_non_null(std::mem::replace(right.as_mut(), Self::Null));
            }
            Self::Conditional {
                condition,
                then_branch,
                else_branch,
            } => {
                push_non_null(std::mem::replace(condition.as_mut(), Self::Null));
                push_non_null(std::mem::replace(then_branch.as_mut(), Self::Null));
                push_non_null(std::mem::replace(else_branch.as_mut(), Self::Null));
            }
        }
    }
}

impl Drop for Expr {
    fn drop(&mut self) {
        if !self.has_non_null_children() {
            return;
        }
        let mut stack = Vec::new();
        self.take_children(&mut stack);
        while let Some(mut node) = stack.pop() {
            if node.has_non_null_children() {
                node.take_children(&mut stack);
            }
        }
    }
}

struct ParsedExpr {
    expr: Expr,
    depth: usize,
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
            let value = self.parse_expr()?.expr;
            return Ok(Stmt::Bind { name, value });
        }

        if let TokenKind::Ident(name) = self.peek_kind().clone() {
            if matches!(self.peek_kind_at(1), TokenKind::Eq) {
                self.advance();
                self.advance();
                let value = self.parse_expr()?.expr;
                return Ok(Stmt::Bind { name, value });
            }
        }

        Ok(Stmt::Expr(self.parse_expr()?.expr))
    }

    fn check_ast_depth(&self, ast_depth: usize) -> Result<(), EvalError> {
        if ast_depth > self.max_depth {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "expression AST nesting exceeded max depth ({})",
                    self.max_depth
                ),
            });
        }
        Ok(())
    }

    fn leaf(&self, expr: Expr) -> Result<ParsedExpr, EvalError> {
        self.check_ast_depth(1)?;
        Ok(ParsedExpr { expr, depth: 1 })
    }

    fn enter_depth(&mut self) -> Result<(), EvalError> {
        self.depth = self.depth.saturating_add(1);
        self.check_ast_depth(self.depth)
    }

    fn leave_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_expr(&mut self) -> Result<ParsedExpr, EvalError> {
        self.enter_depth()?;
        let parsed = self.parse_pipeline();
        self.leave_depth();
        parsed
    }

    fn parse_pipeline(&mut self) -> Result<ParsedExpr, EvalError> {
        let mut current = self.parse_conditional()?;
        while matches!(self.peek_kind(), TokenKind::PipeGt) {
            self.check_ast_depth(current.depth.saturating_add(1))?;
            self.advance();
            self.skip_newlines();
            let callee = self.expect_ident()?;
            let mut max_arg_depth = current.depth;
            let mut args = vec![current.expr];
            if matches!(self.peek_kind(), TokenKind::LParen) {
                self.advance();
                self.parse_arg_list_into(&mut args, &mut max_arg_depth)?;
            }
            let next_depth = max_arg_depth.saturating_add(1);
            self.check_ast_depth(next_depth)?;
            current = ParsedExpr {
                expr: Expr::Call { callee, args },
                depth: next_depth,
            };
        }
        Ok(current)
    }

    fn parse_conditional(&mut self) -> Result<ParsedExpr, EvalError> {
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
            let next_depth = condition
                .depth
                .max(then_branch.depth)
                .max(else_branch.depth)
                .saturating_add(1);
            self.check_ast_depth(next_depth)?;
            return Ok(ParsedExpr {
                expr: Expr::Conditional {
                    condition: Box::new(condition.expr),
                    then_branch: Box::new(then_branch.expr),
                    else_branch: Box::new(else_branch.expr),
                },
                depth: next_depth,
            });
        }

        let condition = self.parse_or()?;
        if matches!(self.peek_kind(), TokenKind::Question) {
            self.check_ast_depth(condition.depth.saturating_add(1))?;
            self.advance();
            self.skip_newlines();
            let then_branch = self.parse_expr()?;
            self.skip_newlines();
            self.expect_kind(&TokenKind::Colon)?;
            self.skip_newlines();
            let else_branch = self.parse_expr()?;
            let next_depth = condition
                .depth
                .max(then_branch.depth)
                .max(else_branch.depth)
                .saturating_add(1);
            self.check_ast_depth(next_depth)?;
            return Ok(ParsedExpr {
                expr: Expr::Conditional {
                    condition: Box::new(condition.expr),
                    then_branch: Box::new(then_branch.expr),
                    else_branch: Box::new(else_branch.expr),
                },
                depth: next_depth,
            });
        }
        Ok(condition)
    }

    fn parse_or(&mut self) -> Result<ParsedExpr, EvalError> {
        let mut current = self.parse_and()?;
        while matches!(self.peek_kind(), TokenKind::Or) {
            self.check_ast_depth(current.depth.saturating_add(1))?;
            self.advance();
            self.skip_newlines();
            let right = self.parse_and()?;
            let next_depth = current.depth.max(right.depth).saturating_add(1);
            self.check_ast_depth(next_depth)?;
            current = ParsedExpr {
                expr: Expr::Binary {
                    op: BinaryOp::Or,
                    left: Box::new(current.expr),
                    right: Box::new(right.expr),
                },
                depth: next_depth,
            };
        }
        Ok(current)
    }

    fn parse_and(&mut self) -> Result<ParsedExpr, EvalError> {
        let mut current = self.parse_equality()?;
        while matches!(self.peek_kind(), TokenKind::And) {
            self.check_ast_depth(current.depth.saturating_add(1))?;
            self.advance();
            self.skip_newlines();
            let right = self.parse_equality()?;
            let next_depth = current.depth.max(right.depth).saturating_add(1);
            self.check_ast_depth(next_depth)?;
            current = ParsedExpr {
                expr: Expr::Binary {
                    op: BinaryOp::And,
                    left: Box::new(current.expr),
                    right: Box::new(right.expr),
                },
                depth: next_depth,
            };
        }
        Ok(current)
    }

    fn parse_equality(&mut self) -> Result<ParsedExpr, EvalError> {
        let mut current = self.parse_comparison()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::EqEq => BinaryOp::Eq,
                TokenKind::BangEq => BinaryOp::Ne,
                _ => break,
            };
            self.check_ast_depth(current.depth.saturating_add(1))?;
            self.advance();
            self.skip_newlines();
            let right = self.parse_comparison()?;
            let next_depth = current.depth.max(right.depth).saturating_add(1);
            self.check_ast_depth(next_depth)?;
            current = ParsedExpr {
                expr: Expr::Binary {
                    op,
                    left: Box::new(current.expr),
                    right: Box::new(right.expr),
                },
                depth: next_depth,
            };
        }
        Ok(current)
    }

    fn parse_comparison(&mut self) -> Result<ParsedExpr, EvalError> {
        let mut current = self.parse_additive()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Lt => BinaryOp::Lt,
                TokenKind::LtEq => BinaryOp::Le,
                TokenKind::Gt => BinaryOp::Gt,
                TokenKind::GtEq => BinaryOp::Ge,
                _ => break,
            };
            self.check_ast_depth(current.depth.saturating_add(1))?;
            self.advance();
            self.skip_newlines();
            let right = self.parse_additive()?;
            let next_depth = current.depth.max(right.depth).saturating_add(1);
            self.check_ast_depth(next_depth)?;
            current = ParsedExpr {
                expr: Expr::Binary {
                    op,
                    left: Box::new(current.expr),
                    right: Box::new(right.expr),
                },
                depth: next_depth,
            };
        }
        Ok(current)
    }

    fn parse_additive(&mut self) -> Result<ParsedExpr, EvalError> {
        let mut current = self.parse_multiplicative()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.check_ast_depth(current.depth.saturating_add(1))?;
            self.advance();
            self.skip_newlines();
            let right = self.parse_multiplicative()?;
            let next_depth = current.depth.max(right.depth).saturating_add(1);
            self.check_ast_depth(next_depth)?;
            current = ParsedExpr {
                expr: Expr::Binary {
                    op,
                    left: Box::new(current.expr),
                    right: Box::new(right.expr),
                },
                depth: next_depth,
            };
        }
        Ok(current)
    }

    fn parse_multiplicative(&mut self) -> Result<ParsedExpr, EvalError> {
        let mut current = self.parse_power()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                TokenKind::SlashSlash => BinaryOp::FloorDiv,
                TokenKind::Percent => BinaryOp::Rem,
                _ => break,
            };
            self.check_ast_depth(current.depth.saturating_add(1))?;
            self.advance();
            self.skip_newlines();
            let right = self.parse_power()?;
            let next_depth = current.depth.max(right.depth).saturating_add(1);
            self.check_ast_depth(next_depth)?;
            current = ParsedExpr {
                expr: Expr::Binary {
                    op,
                    left: Box::new(current.expr),
                    right: Box::new(right.expr),
                },
                depth: next_depth,
            };
        }
        Ok(current)
    }

    fn parse_power(&mut self) -> Result<ParsedExpr, EvalError> {
        let base = self.parse_unary()?;
        if matches!(self.peek_kind(), TokenKind::StarStar) {
            self.check_ast_depth(base.depth.saturating_add(1))?;
            self.advance();
            self.skip_newlines();
            self.enter_depth()?;
            let exponent = self.parse_power();
            self.leave_depth();
            let exponent = exponent?;
            let next_depth = base.depth.max(exponent.depth).saturating_add(1);
            self.check_ast_depth(next_depth)?;
            return Ok(ParsedExpr {
                expr: Expr::Binary {
                    op: BinaryOp::Pow,
                    left: Box::new(base.expr),
                    right: Box::new(exponent.expr),
                },
                depth: next_depth,
            });
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<ParsedExpr, EvalError> {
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
            let operand = operand?;
            let next_depth = operand.depth.saturating_add(1);
            self.check_ast_depth(next_depth)?;
            return Ok(ParsedExpr {
                expr: Expr::Unary {
                    op: unary_op,
                    operand: Box::new(operand.expr),
                },
                depth: next_depth,
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<ParsedExpr, EvalError> {
        let mut current = self.parse_primary()?;
        loop {
            match self.peek_kind() {
                TokenKind::Dot => {
                    let next_depth = current.depth.saturating_add(1);
                    self.check_ast_depth(next_depth)?;
                    self.advance();
                    let field = self.expect_ident()?;
                    current = ParsedExpr {
                        expr: Expr::Member {
                            target: Box::new(current.expr),
                            field,
                        },
                        depth: next_depth,
                    };
                }
                TokenKind::LBracket => {
                    self.check_ast_depth(current.depth.saturating_add(1))?;
                    self.advance();
                    self.skip_newlines();
                    let index = self.parse_expr()?;
                    self.skip_newlines();
                    self.expect_kind(&TokenKind::RBracket)?;
                    let next_depth = current.depth.max(index.depth).saturating_add(1);
                    self.check_ast_depth(next_depth)?;
                    current = ParsedExpr {
                        expr: Expr::Index {
                            target: Box::new(current.expr),
                            index: Box::new(index.expr),
                        },
                        depth: next_depth,
                    };
                }
                _ => break,
            }
        }
        Ok(current)
    }

    fn parse_primary(&mut self) -> Result<ParsedExpr, EvalError> {
        match self.peek_kind().clone() {
            TokenKind::Null => {
                self.advance();
                self.leaf(Expr::Null)
            }
            TokenKind::True => {
                self.advance();
                self.leaf(Expr::Bool(true))
            }
            TokenKind::False => {
                self.advance();
                self.leaf(Expr::Bool(false))
            }
            TokenKind::Int(val) => {
                self.advance();
                self.leaf(Expr::Int(val))
            }
            TokenKind::Float(val) => {
                self.advance();
                self.leaf(Expr::Float(val))
            }
            TokenKind::String(text) => {
                self.advance();
                self.leaf(Expr::String(text))
            }
            TokenKind::Ident(name) => {
                self.advance();
                if matches!(self.peek_kind(), TokenKind::LParen) {
                    self.advance();
                    let mut args = Vec::new();
                    let mut max_arg_depth: usize = 0;
                    self.parse_arg_list_into(&mut args, &mut max_arg_depth)?;
                    let depth = if args.is_empty() {
                        1
                    } else {
                        max_arg_depth.saturating_add(1)
                    };
                    self.check_ast_depth(depth)?;
                    Ok(ParsedExpr {
                        expr: Expr::Call { callee: name, args },
                        depth,
                    })
                } else {
                    self.leaf(Expr::Ident(name))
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

    fn parse_arg_list_into(
        &mut self,
        args: &mut Vec<Expr>,
        max_arg_depth: &mut usize,
    ) -> Result<(), EvalError> {
        self.skip_newlines();
        if matches!(self.peek_kind(), TokenKind::RParen) {
            self.advance();
            return Ok(());
        }
        loop {
            let parsed = self.parse_expr()?;
            *max_arg_depth = (*max_arg_depth).max(parsed.depth);
            args.push(parsed.expr);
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

    fn parse_array_literal(&mut self) -> Result<ParsedExpr, EvalError> {
        self.expect_kind(&TokenKind::LBracket)?;
        self.skip_newlines();
        let mut items = Vec::new();
        if matches!(self.peek_kind(), TokenKind::RBracket) {
            self.advance();
            return self.leaf(Expr::Array(items));
        }
        let mut max_item_depth: usize = 0;
        loop {
            let parsed = self.parse_expr()?;
            max_item_depth = max_item_depth.max(parsed.depth);
            items.push(parsed.expr);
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
        let depth = max_item_depth.saturating_add(1);
        self.check_ast_depth(depth)?;
        Ok(ParsedExpr {
            expr: Expr::Array(items),
            depth,
        })
    }

    fn parse_object_literal(&mut self) -> Result<ParsedExpr, EvalError> {
        self.expect_kind(&TokenKind::LBrace)?;
        self.skip_newlines();
        let mut entries = Vec::new();
        if matches!(self.peek_kind(), TokenKind::RBrace) {
            self.advance();
            return self.leaf(Expr::Object(entries));
        }
        let mut max_value_depth: usize = 0;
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
            let parsed = self.parse_expr()?;
            max_value_depth = max_value_depth.max(parsed.depth);
            entries.push((key, parsed.expr));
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
        let depth = max_value_depth.saturating_add(1);
        self.check_ast_depth(depth)?;
        Ok(ParsedExpr {
            expr: Expr::Object(entries),
            depth,
        })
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

#[cfg(test)]
mod tests {
    use super::{BinaryOp, Expr};

    #[test]
    fn iterative_expr_drop_tears_down_deep_chains_without_stack_overflow() {
        let handle = std::thread::Builder::new()
            .name("expr-iterative-drop".to_owned())
            .stack_size(512 * 1024)
            .spawn(|| {
                let mut member_chain = Expr::Ident("root".to_owned());
                for _ in 0..40_000 {
                    member_chain = Expr::Member {
                        target: Box::new(member_chain),
                        field: "next".to_owned(),
                    };
                }
                drop(member_chain);

                let mut binary_chain = Expr::Int(1);
                for _ in 0..40_000 {
                    binary_chain = Expr::Binary {
                        op: BinaryOp::Add,
                        left: Box::new(binary_chain),
                        right: Box::new(Expr::Int(1)),
                    };
                }
                drop(binary_chain);

                let mut call_chain = Expr::Int(1);
                for _ in 0..40_000 {
                    call_chain = Expr::Call {
                        callee: "abs".to_owned(),
                        args: vec![call_chain],
                    };
                }
                drop(call_chain);
            })
            .unwrap();
        handle.join().unwrap();
    }
}
