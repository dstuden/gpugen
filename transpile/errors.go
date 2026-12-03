package transpile

import (
	"fmt"
	"go/token"
	"path/filepath"
)

type Error struct {
	Pos token.Position
	Msg string
}

func (e *Error) Error() string {
	return fmt.Sprintf("%s:%d: %s", filepath.Base(e.Pos.Filename), e.Pos.Line, e.Msg)
}

func errorAt(fset *token.FileSet, p token.Pos, format string, args ...any) error {
	return &Error{Pos: fset.Position(p), Msg: fmt.Sprintf(format, args...)}
}
