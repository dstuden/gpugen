package transpile

import (
	"fmt"
	"go/format"
	"go/token"
	"go/types"
	"maps"
	"path"
	"slices"
	"strings"
)

const runtimePkg = "github.com/dstuden/gpugen/gpu"

func goFile(pkg *types.Package, kernels []*Kernel) ([]byte, error) {
	imports := map[string]bool{"embed": true, runtimePkg: true}
	qualifier := func(p *types.Package) string {
		if p == pkg {
			return ""
		}
		imports[p.Path()] = true
		return p.Name()
	}

	var funcs strings.Builder
	for _, k := range kernels {
		threads := "threads"
		var params, scalars, buffers []string
		for _, p := range k.params[1:] {
			if p.name == threads {
				threads = "gpuThreads"
			}
			params = append(params, p.name+" "+types.TypeString(p.v.Type(), qualifier))
			if p.kind == paramScalar {
				scalars = append(scalars, "gpu.Bits("+p.name+")")
			} else {
				buffers = append(buffers, "gpu.Bytes("+p.name+")")
			}
		}
		scalarArg := "nil"
		if len(scalars) > 0 {
			scalarArg = "[]uint32{" + strings.Join(scalars, ", ") + "}"
		}
		run := "Run" + k.Name
		if !token.IsExported(k.Name) {
			run = "run" + upperFirst(k.Name)
		}
		kernelVar := "gpugen" + upperFirst(k.Name)

		fmt.Fprintf(&funcs, "\nvar %s = gpu.NewKernel(gpugenShaders, %q)\n\n", kernelVar, path.Join(ShaderDir, k.Name+".wgsl"))
		fmt.Fprintf(&funcs, "func %s(%s) error {\n\treturn %s.Run(%s)\n}\n",
			run,
			strings.Join(append([]string{threads + " int"}, params...), ", "),
			kernelVar,
			strings.Join(append([]string{threads, scalarArg}, buffers...), ", "))
	}

	var std, other strings.Builder
	for _, p := range slices.Sorted(maps.Keys(imports)) {
		first, _, _ := strings.Cut(p, "/")
		if strings.Contains(first, ".") {
			fmt.Fprintf(&other, "\t%q\n", p)
		} else {
			fmt.Fprintf(&std, "\t%q\n", p)
		}
	}
	src := fmt.Sprintf("%s\n\npackage %s\n\nimport (\n%s\n%s)\n\n//go:embed %s\nvar gpugenShaders embed.FS\n%s",
		Header, pkg.Name(), std.String(), other.String(), ShaderDir, funcs.String())
	return format.Source([]byte(src))
}

func upperFirst(s string) string {
	return strings.ToUpper(s[:1]) + s[1:]
}
