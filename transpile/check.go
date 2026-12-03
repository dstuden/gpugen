package transpile

import (
	"errors"
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"slices"
	"strings"

	"golang.org/x/tools/go/packages"
)

const directive = "//gpu:kernel"

type paramKind uint8

const (
	paramID paramKind = iota
	paramScalar
	paramSlice
)

type param struct {
	name    string
	kind    paramKind
	wgsl    string
	written bool
	v       *types.Var
}

func isDirective(c *ast.Comment) bool {
	d, ok := ast.ParseDirective(c.Slash, c.Text)
	return ok && d.Tool == "gpu" && d.Name == "kernel" && d.Args == ""
}

func find(pkg *packages.Package) ([]*ast.FuncDecl, []error) {
	var decls []*ast.FuncDecl
	var errs []error
	for _, file := range pkg.Syntax {
		docs := map[*ast.CommentGroup]bool{}
		for _, d := range file.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok && fd.Doc != nil {
				docs[fd.Doc] = true
				if slices.ContainsFunc(fd.Doc.List, isDirective) {
					decls = append(decls, fd)
				}
			}
		}
		for _, g := range file.Comments {
			for _, c := range g.List {
				switch {
				case isDirective(c) && !docs[g]:
					errs = append(errs, errorAt(pkg.Fset, c.Pos(), "%s must directly precede a function declaration", directive))
				case !isDirective(c) && strings.Contains(c.Text, "gpu:kernel"):
					errs = append(errs, errorAt(pkg.Fset, c.Pos(), "malformed directive; did you mean %s?", directive))
				}
			}
		}
	}
	return decls, errs
}

func check(pkg *packages.Package, fd *ast.FuncDecl) (*Kernel, []error) {
	var errs []error
	errorf := func(p token.Pos, format string, args ...any) {
		errs = append(errs, errorAt(pkg.Fset, p, format, args...))
	}

	qf := types.RelativeTo(pkg.Types)
	name := fd.Name.Name
	sig := pkg.TypesInfo.Defs[fd.Name].(*types.Func).Signature()
	if sig.Recv() != nil {
		errorf(fd.Pos(), "%s is a method; kernels must be plain functions", name)
	}
	if sig.TypeParams().Len() > 0 {
		errorf(fd.Pos(), "%s is generic; kernels can't have type parameters", name)
	}
	if sig.Results().Len() > 0 {
		errorf(fd.Pos(), "%s returns values; write results into a slice parameter instead", name)
	}
	if sig.Variadic() {
		errorf(fd.Pos(), "%s is variadic; kernels can't be", name)
	}
	vars := sig.Params()
	if fd.Body == nil || vars.Len() == 0 {
		errorf(fd.Pos(), "%s needs a body and the thread index (id uint32) as its first parameter", name)
		return nil, errs
	}

	written := writtenSlices(pkg.TypesInfo, fd.Body)
	params := make([]param, vars.Len())
	for i := range vars.Len() {
		v := vars.At(i)
		p := param{name: v.Name(), v: v}
		if p.name == "" || p.name == "_" {
			errorf(fd.Pos(), "parameter %d of %s needs a name", i+1, name)
		}
		switch slice, isSlice := v.Type().Underlying().(*types.Slice); {
		case i == 0:
			if wgsl, err := scalarOf(v.Type(), qf); err != nil || wgsl != "u32" {
				errorf(v.Pos(), "first parameter %s must be the thread index of type uint32, not %s", p.name, types.TypeString(v.Type(), qf))
			}
			p.kind, p.wgsl = paramID, "u32"
		case isSlice:
			wgsl, err := scalarOf(slice.Elem(), qf)
			if err != nil {
				errorf(v.Pos(), "parameter %s: element type %v", p.name, err)
			}
			p.kind, p.wgsl, p.written = paramSlice, wgsl, written[v]
		default:
			wgsl, err := scalarOf(v.Type(), qf)
			if err != nil {
				errorf(v.Pos(), "parameter %s: %v", p.name, err)
			}
			p.kind, p.wgsl = paramScalar, wgsl
		}
		params[i] = p
	}
	if len(errs) > 0 {
		return nil, errs
	}
	return &Kernel{Name: name, decl: fd, pkg: pkg, params: params}, nil
}

func writtenSlices(info *types.Info, body *ast.BlockStmt) map[*types.Var]bool {
	written := map[*types.Var]bool{}
	ast.Inspect(body, func(n ast.Node) bool {
		var targets []ast.Expr
		switch n := n.(type) {
		case *ast.AssignStmt:
			targets = n.Lhs
		case *ast.IncDecStmt:
			targets = []ast.Expr{n.X}
		}
		for _, e := range targets {
			if ix, ok := ast.Unparen(e).(*ast.IndexExpr); ok {
				if id, ok := ast.Unparen(ix.X).(*ast.Ident); ok {
					if v, ok := info.Uses[id].(*types.Var); ok {
						written[v] = true
					}
				}
			}
		}
		return true
	})
	return written
}

func scalarOf(typ types.Type, qf types.Qualifier) (string, error) {
	t := types.TypeString(typ, qf)
	b, ok := typ.Underlying().(*types.Basic)
	if !ok {
		return "", fmt.Errorf("%s isn't supported; use float32, uint32, int32 or a slice of them", t)
	}
	switch b.Kind() {
	case types.Float32:
		return "f32", nil
	case types.Uint32:
		return "u32", nil
	case types.Int32:
		return "i32", nil
	case types.Int, types.Uint, types.Int64, types.Uint64, types.Uintptr:
		return "", fmt.Errorf("%s is 64-bit on the host; use int32 or uint32", t)
	case types.Float64:
		return "", fmt.Errorf("%s is 64-bit; use float32", t)
	case types.Int8, types.Int16, types.Uint8, types.Uint16:
		return "", fmt.Errorf("%s is narrower than 32 bits; use int32 or uint32", t)
	case types.Bool:
		return "", errors.New("bool isn't supported; use uint32 (0 or 1)")
	}
	return "", fmt.Errorf("%s isn't supported; use float32, uint32 or int32", t)
}
