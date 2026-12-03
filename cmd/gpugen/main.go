package main

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/dstuden/gpugen/transpile"
	"golang.org/x/tools/go/packages"
)

func main() {
	pkgs, err := transpile.Load(".")
	if err == nil {
		for _, pkg := range pkgs {
			err = errors.Join(err, generate(pkg))
		}
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func generate(pkg *packages.Package) error {
	kernels, src, err := transpile.Package(pkg)
	if err != nil {
		return err
	}
	dir := filepath.Dir(pkg.GoFiles[0])
	shaders := filepath.Join(dir, transpile.ShaderDir)

	keep := map[string]bool{}
	for _, k := range kernels {
		path := filepath.Join(shaders, k.Name+".wgsl")
		keep[path] = true
		if err := writeIfChanged(path, []byte(k.Shader)); err != nil {
			return err
		}
	}
	existing, _ := filepath.Glob(filepath.Join(shaders, "*.wgsl"))
	for _, path := range existing {
		if !keep[path] {
			if err := removeGenerated(path); err != nil {
				return err
			}
		}
	}

	path := filepath.Join(dir, transpile.GoFileName)
	if src == nil {
		return removeGenerated(path)
	}
	return writeIfChanged(path, src)
}

func writeIfChanged(path string, data []byte) error {
	if old, err := os.ReadFile(path); err == nil && bytes.Equal(old, data) {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func removeGenerated(path string) error {
	data, err := os.ReadFile(path)
	switch {
	case errors.Is(err, os.ErrNotExist):
		return nil
	case err != nil:
		return err
	case !bytes.HasPrefix(data, []byte(transpile.Header)):
		return nil
	}
	return os.Remove(path)
}
