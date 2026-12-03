package transpile

import (
	"flag"
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/tools/go/packages"
)

var update = flag.Bool("update", false, "rewrite golden files")

func TestKernels(t *testing.T) {
	kernels, src, err := Package(load(t, "kernels"))
	if err != nil {
		t.Fatal(err)
	}
	golden(t, filepath.Join("testdata", "kernels", "gpugen.go.golden"), string(src))
	for _, k := range kernels {
		golden(t, filepath.Join("testdata", "kernels", k.Name+".wgsl"), k.Shader)
	}
}

func TestErrors(t *testing.T) {
	_, _, err := Package(load(t, "errors"))
	if err == nil {
		t.Fatal("no errors reported")
	}
	golden(t, filepath.Join("testdata", "errors", "errors.golden"), err.Error()+"\n")
}

func load(t *testing.T, dir string) *packages.Package {
	t.Helper()
	pkgs, err := Load("./" + filepath.Join("testdata", dir))
	if err != nil {
		t.Fatal(err)
	}
	return pkgs[0]
}

func golden(t *testing.T, path, got string) {
	t.Helper()
	if *update {
		if err := os.WriteFile(path, []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("%v (run go test ./transpile -update)", err)
	}
	if got != string(want) {
		t.Errorf("%s differs (run with -update if intended)\n--- got:\n%s--- want:\n%s", path, got, want)
	}
}
