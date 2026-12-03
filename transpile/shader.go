package transpile

import (
	"errors"
	"fmt"
	"strings"

	"github.com/gogpu/naga/valid"
	"github.com/gogpu/naga/wgsl"
)

const workgroupSize = 64

func (k *Kernel) translate() []error {
	var b strings.Builder
	b.WriteString(Header + "\n\nstruct Params {\n    gpu_n: u32,\n")
	for _, p := range k.params {
		if p.kind == paramScalar {
			fmt.Fprintf(&b, "    %s: %s,\n", p.name, p.wgsl)
		}
	}
	b.WriteString("}\n\n@group(0) @binding(0) var<uniform> params: Params;\n")
	binding := 1
	for _, p := range k.params {
		if p.kind != paramSlice {
			continue
		}
		access := "read"
		if p.written {
			access = "read_write"
		}
		fmt.Fprintf(&b, "@group(0) @binding(%d) var<storage, %s> %s: array<%s>;\n", binding, access, p.name, p.wgsl)
		binding++
	}

	id := k.params[0].name
	fmt.Fprintf(&b, "\n@compute @workgroup_size(%d)\n", workgroupSize)
	fmt.Fprintf(&b, "fn %s(@builtin(global_invocation_id) gpu_gid: vec3<u32>, @builtin(num_workgroups) gpu_nwg: vec3<u32>) {\n", k.Name)
	fmt.Fprintf(&b, "    var %s = gpu_gid.x + gpu_gid.y * gpu_nwg.x * %du;\n", id, workgroupSize)
	fmt.Fprintf(&b, "    if %s >= params.gpu_n {\n        return;\n    }\n", id)

	t := &translator{k: k, info: k.pkg.TypesInfo, b: &b, depth: 1}
	for _, p := range k.params {
		if p.kind == paramScalar {
			t.line("var " + p.name + " = params." + p.name + ";")
		}
	}
	t.stmts(k.decl.Body.List)
	b.WriteString("}\n")
	if len(t.errs) > 0 {
		return t.errs
	}

	if err := validate(k.Name, b.String()); err != nil {
		return []error{errorAt(k.pkg.Fset, k.decl.Pos(), "internal error: generated invalid WGSL for %s:\n%v", k.Name, err)}
	}
	k.Shader = b.String()
	return nil
}

func validate(name, src string) error {
	m, _, err := wgsl.Parse(src, wgsl.ParseOptions{})
	if err != nil {
		if pe, ok := errors.AsType[*wgsl.ParseError](err); ok {
			return errors.New(pe.Format(src, name+".wgsl"))
		}
		return err
	}
	_, err = valid.Validate(m, valid.Options{})
	return err
}
