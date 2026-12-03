package transpile

import (
	"fmt"
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"math"
	"strconv"
	"strings"
)

type translator struct {
	k     *Kernel
	info  *types.Info
	b     *strings.Builder
	depth int
	errs  []error
	tmp   int
}

func (t *translator) errorf(n ast.Node, format string, args ...any) {
	t.errs = append(t.errs, errorAt(t.k.pkg.Fset, n.Pos(), format, args...))
}

func (t *translator) typeString(typ types.Type) string {
	return types.TypeString(typ, types.RelativeTo(t.k.pkg.Types))
}

func (t *translator) line(s string) {
	for range t.depth {
		t.b.WriteString("    ")
	}
	t.b.WriteString(s)
	t.b.WriteByte('\n')
}

func (t *translator) open(s string) {
	t.line(s)
	t.depth++
}

func (t *translator) reopen(s string) {
	t.depth--
	t.open(s)
}

func (t *translator) close() {
	t.depth--
	t.line("}")
}

func (t *translator) temp(prefix string) string {
	t.tmp++
	return fmt.Sprintf("gpu_%s%d", prefix, t.tmp)
}

func (t *translator) stmts(list []ast.Stmt) {
	for _, s := range list {
		t.stmt(s)
	}
}

func (t *translator) inline(s ast.Stmt) string {
	if s == nil {
		return ""
	}
	saved, depth := t.b, t.depth
	t.b, t.depth = new(strings.Builder), 0
	t.stmt(s)
	out := t.b.String()
	t.b, t.depth = saved, depth
	return strings.TrimSuffix(strings.TrimSpace(out), ";")
}

func (t *translator) stmt(s ast.Stmt) {
	switch s := s.(type) {
	case *ast.AssignStmt:
		t.assign(s)
	case *ast.IncDecStmt:
		t.line(t.expr(s.X) + s.Tok.String() + ";")
	case *ast.DeclStmt:
		t.decl(s)
	case *ast.BlockStmt:
		t.open("{")
		t.stmts(s.List)
		t.close()
	case *ast.IfStmt:
		t.ifStmt(s)
	case *ast.ForStmt:
		t.forStmt(s)
	case *ast.RangeStmt:
		t.rangeStmt(s)
	case *ast.SwitchStmt:
		t.switchStmt(s)
	case *ast.BranchStmt:
		switch {
		case s.Label != nil:
			t.errorf(s, "labels aren't supported in kernels")
		case s.Tok == token.BREAK, s.Tok == token.CONTINUE:
			t.line(s.Tok.String() + ";")
		default:
			t.errorf(s, "%s isn't supported in kernels", s.Tok)
		}
	case *ast.ReturnStmt:
		t.line("return;")
	case *ast.ExprStmt:
		t.expr(s.X)
	case *ast.LabeledStmt:
		t.errorf(s, "labels aren't supported in kernels")
	case *ast.GoStmt:
		t.errorf(s, "go statements aren't supported in kernels")
	case *ast.DeferStmt:
		t.errorf(s, "defer isn't supported in kernels")
	case *ast.EmptyStmt:
	default:
		t.errorf(s, "statement isn't supported in kernels")
	}
}

func (t *translator) assign(s *ast.AssignStmt) {
	if len(s.Lhs) != 1 || len(s.Rhs) != 1 {
		t.errorf(s, "assigning several values at once isn't supported in kernels")
		return
	}
	lhs, rhs := s.Lhs[0], s.Rhs[0]
	switch s.Tok {
	case token.DEFINE:
		t.define(lhs.(*ast.Ident), rhs)
	case token.AND_NOT_ASSIGN:
		l := t.expr(lhs)
		t.line(l + " = " + l + " & ~" + t.expr(rhs) + ";")
	case token.SHL_ASSIGN, token.SHR_ASSIGN:
		t.line(t.expr(lhs) + " " + s.Tok.String() + " " + t.shiftAmount(rhs) + ";")
	default:
		t.line(t.expr(lhs) + " " + s.Tok.String() + " " + t.expr(rhs) + ";")
	}
}

func (t *translator) define(id *ast.Ident, value ast.Expr) {
	if id.Name == "_" {
		if value != nil {
			t.line("_ = " + t.expr(value) + ";")
		}
		return
	}
	typ := t.info.Defs[id].Type()
	wgsl, ok := localType(typ)
	switch {
	case !ok:
		t.errorf(id, "%s has type %s; kernels support float32, uint32, int32, int and bool", id.Name, t.typeString(typ))
	case value == nil:
		t.line("var " + id.Name + ": " + wgsl + ";")
	default:
		t.line("var " + id.Name + ": " + wgsl + " = " + t.expr(value) + ";")
	}
}

func (t *translator) decl(s *ast.DeclStmt) {
	g := s.Decl.(*ast.GenDecl)
	switch g.Tok {
	case token.CONST:
	case token.VAR:
		for _, spec := range g.Specs {
			vs := spec.(*ast.ValueSpec)
			if len(vs.Values) != 0 && len(vs.Values) != len(vs.Names) {
				t.errorf(vs, "assigning several values at once isn't supported in kernels")
				continue
			}
			for i, id := range vs.Names {
				var value ast.Expr
				if len(vs.Values) > 0 {
					value = vs.Values[i]
				}
				t.define(id, value)
			}
		}
	default:
		t.errorf(s, "%s declarations aren't supported in kernels", g.Tok)
	}
}

func (t *translator) ifStmt(s *ast.IfStmt) {
	if s.Init != nil {
		t.open("{")
		t.stmt(s.Init)
		defer t.close()
	}
	t.open("if " + t.expr(s.Cond) + " {")
	t.stmts(s.Body.List)
	for {
		switch e := s.Else.(type) {
		case nil:
			t.close()
			return
		case *ast.BlockStmt:
			t.reopen("} else {")
			t.stmts(e.List)
			t.close()
			return
		case *ast.IfStmt:
			if e.Init != nil {
				t.reopen("} else {")
				t.ifStmt(e)
				t.close()
				return
			}
			t.reopen("} else if " + t.expr(e.Cond) + " {")
			t.stmts(e.Body.List)
			s = e
		}
	}
}

func (t *translator) forStmt(s *ast.ForStmt) {
	switch {
	case s.Init == nil && s.Cond == nil && s.Post == nil:
		t.open("loop {")
	case s.Init == nil && s.Post == nil:
		t.open("while " + t.expr(s.Cond) + " {")
	default:
		init := t.inline(s.Init)
		var cond string
		if s.Cond != nil {
			cond = t.expr(s.Cond)
		}
		t.open("for (" + init + "; " + cond + "; " + t.inline(s.Post) + ") {")
	}
	t.stmts(s.Body.List)
	t.close()
}

func (t *translator) rangeStmt(s *ast.RangeStmt) {
	if s.Tok == token.ASSIGN {
		t.errorf(s, "range with = isn't supported in kernels; use :=")
		return
	}
	xt := t.info.TypeOf(s.X)
	var typ, bound, elem, slice string
	if u, ok := xt.Underlying().(*types.Slice); ok {
		slice = t.slice(s.X)
		typ, bound = "i32", "i32(arrayLength(&"+slice+"))"
		elem, _ = localType(u.Elem())
	} else if b, ok := xt.Underlying().(*types.Basic); ok && b.Info()&types.IsInteger != 0 {
		typ, _ = localType(types.Default(xt))
		bound = t.expr(s.X)
	}
	if typ == "" {
		t.errorf(s.X, "can't range over %s in a kernel", t.typeString(xt))
		return
	}

	end, i := t.temp("end"), t.temp("i")
	t.open("{")
	t.line("let " + end + ": " + typ + " = " + bound + ";")
	t.open(fmt.Sprintf("for (var %s: %s = 0%c; %s < %s; %s++) {", i, typ, typ[0], i, end, i))
	if id, ok := s.Key.(*ast.Ident); ok && id.Name != "_" {
		t.line("var " + id.Name + ": " + typ + " = " + i + ";")
	}
	if id, ok := s.Value.(*ast.Ident); ok && id.Name != "_" {
		t.line("var " + id.Name + ": " + elem + " = " + slice + "[" + i + "];")
	}
	t.stmts(s.Body.List)
	t.close()
	t.close()
}

func (t *translator) switchStmt(s *ast.SwitchStmt) {
	if s.Init != nil {
		t.open("{")
		t.stmt(s.Init)
		defer t.close()
	}
	var tag string
	if s.Tag != nil {
		tag = t.temp("tag")
		t.line("let " + tag + " = " + t.expr(s.Tag) + ";")
	}

	t.open("switch 0i {")
	t.open("default: {")
	var def *ast.CaseClause
	chain := false
	for _, c := range s.Body.List {
		c := c.(*ast.CaseClause)
		if c.List == nil {
			def = c
			continue
		}
		conds := make([]string, len(c.List))
		for i, e := range c.List {
			conds[i] = t.expr(e)
			if tag != "" {
				conds[i] = "(" + tag + " == " + conds[i] + ")"
			}
		}
		cond := strings.Join(conds, " || ")
		if chain {
			t.reopen("} else if " + cond + " {")
		} else {
			t.open("if " + cond + " {")
		}
		chain = true
		t.stmts(c.Body)
	}
	switch {
	case chain && def != nil:
		t.reopen("} else {")
		t.stmts(def.Body)
		t.close()
	case chain:
		t.close()
	case def != nil:
		t.stmts(def.Body)
	}
	t.close()
	t.close()
}

func (t *translator) expr(e ast.Expr) string {
	if tv := t.info.Types[e]; tv.Value != nil {
		return t.literal(e, tv.Type, tv.Value)
	}
	switch e := e.(type) {
	case *ast.Ident:
		return t.ident(e)
	case *ast.ParenExpr:
		return t.expr(e.X)
	case *ast.UnaryExpr:
		return t.unary(e)
	case *ast.BinaryExpr:
		return t.binary(e)
	case *ast.IndexExpr:
		return t.slice(e.X) + "[" + t.expr(e.Index) + "]"
	case *ast.CallExpr:
		return t.call(e)
	}
	t.errorf(e, "%s isn't supported in kernels", types.ExprString(e))
	return ""
}

func (t *translator) param(v *types.Var) *param {
	for i := range t.k.params {
		if t.k.params[i].v == v {
			return &t.k.params[i]
		}
	}
	return nil
}

func (t *translator) ident(e *ast.Ident) string {
	if e.Name == "_" {
		return "_"
	}
	v, ok := t.info.Uses[e].(*types.Var)
	if !ok {
		t.errorf(e, "%s can't be used in a kernel", e.Name)
		return ""
	}
	switch p := t.param(v); {
	case v.Pkg() != nil && v.Parent() == v.Pkg().Scope():
		t.errorf(e, "package-level variable %s can't be used in a kernel; pass it as a parameter", e.Name)
	case p != nil && p.kind == paramSlice:
		t.errorf(e, "slice %s can only be indexed, passed to len or ranged over in a kernel", e.Name)
	default:
		return e.Name
	}
	return ""
}

func (t *translator) slice(e ast.Expr) string {
	if id, ok := ast.Unparen(e).(*ast.Ident); ok {
		if v, ok := t.info.Uses[id].(*types.Var); ok {
			if p := t.param(v); p != nil && p.kind == paramSlice {
				return id.Name
			}
		}
	}
	t.errorf(e, "%s isn't a slice parameter of the kernel", types.ExprString(e))
	return ""
}

func (t *translator) unary(e *ast.UnaryExpr) string {
	x := t.expr(e.X)
	switch e.Op {
	case token.ADD:
		return x
	case token.SUB:
		if wgsl, _ := localType(t.info.TypeOf(e.X)); wgsl == "u32" {
			return "(0u - " + x + ")"
		}
		return prefix("-", x)
	case token.NOT:
		return prefix("!", x)
	case token.XOR:
		return prefix("~", x)
	}
	t.errorf(e, "operator %s isn't supported in kernels", e.Op)
	return ""
}

func prefix(op, x string) string {
	if strings.HasPrefix(x, "-") {
		return op + "(" + x + ")"
	}
	return op + x
}

func (t *translator) binary(e *ast.BinaryExpr) string {
	l := t.expr(e.X)
	switch e.Op {
	case token.SHL, token.SHR:
		return "(" + l + " " + e.Op.String() + " " + t.shiftAmount(e.Y) + ")"
	case token.AND_NOT:
		return "(" + l + " & ~" + t.expr(e.Y) + ")"
	}
	return "(" + l + " " + e.Op.String() + " " + t.expr(e.Y) + ")"
}

func (t *translator) shiftAmount(e ast.Expr) string {
	if v := t.info.Types[e].Value; v != nil {
		return t.literal(e, types.Typ[types.Uint32], v)
	}
	x := t.expr(e)
	if wgsl, _ := localType(t.info.TypeOf(e)); wgsl != "u32" {
		return "u32(" + x + ")"
	}
	return x
}

func (t *translator) call(e *ast.CallExpr) string {
	if tv := t.info.Types[e.Fun]; tv.IsType() {
		to, ok := localType(tv.Type)
		if !ok {
			t.errorf(e, "conversion to %s isn't supported in kernels", t.typeString(tv.Type))
			return ""
		}
		x := t.expr(e.Args[0])
		if from, _ := localType(t.info.TypeOf(e.Args[0])); from == to {
			return x
		}
		return to + "(" + x + ")"
	}

	switch name := t.builtin(e); name {
	case "len":
		return "i32(arrayLength(&" + t.slice(e.Args[0]) + "))"
	case "min", "max":
		x := t.expr(e.Args[0])
		for _, a := range e.Args[1:] {
			x = name + "(" + x + ", " + t.expr(a) + ")"
		}
		return x
	}
	t.errorf(e, "calling %s isn't supported in kernels", types.ExprString(e.Fun))
	return ""
}

func (t *translator) builtin(e *ast.CallExpr) string {
	if id, ok := ast.Unparen(e.Fun).(*ast.Ident); ok {
		if b, ok := t.info.Uses[id].(*types.Builtin); ok {
			return b.Name()
		}
	}
	return ""
}

func (t *translator) literal(n ast.Node, typ types.Type, v constant.Value) string {
	wgsl, ok := localType(typ)
	var s string
	switch {
	case !ok:
		t.errorf(n, "constant of type %s isn't supported in kernels", t.typeString(typ))
		return ""
	case wgsl == "bool":
		return strconv.FormatBool(constant.BoolVal(v))
	case wgsl == "f32":
		f, _ := constant.Float32Val(constant.ToFloat(v))
		s = strconv.FormatFloat(float64(f), 'g', -1, 32)
		if !strings.ContainsAny(s, ".e") {
			s += ".0"
		}
		s += "f"
	case wgsl == "u32":
		u, exact := constant.Uint64Val(constant.ToInt(v))
		if !exact || u > math.MaxUint32 {
			t.errorf(n, "constant %s overflows uint32", v)
			return ""
		}
		s = strconv.FormatUint(u, 10) + "u"
	default:
		i, exact := constant.Int64Val(constant.ToInt(v))
		if !exact || i < math.MinInt32 || i > math.MaxInt32 {
			t.errorf(n, "constant %s overflows int32", v)
			return ""
		}
		if i == math.MinInt32 {
			return "(-2147483647i - 1i)"
		}
		s = strconv.FormatInt(i, 10) + "i"
	}
	if strings.HasPrefix(s, "-") {
		return "(" + s + ")"
	}
	return s
}

func localType(t types.Type) (string, bool) {
	b, ok := t.Underlying().(*types.Basic)
	if !ok {
		return "", false
	}
	switch b.Kind() {
	case types.Bool, types.UntypedBool:
		return "bool", true
	case types.Float32, types.UntypedFloat:
		return "f32", true
	case types.Uint32:
		return "u32", true
	case types.Int32, types.Int, types.UntypedInt, types.UntypedRune:
		return "i32", true
	}
	return "", false
}
