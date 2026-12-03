package kernels

//gpu:kernel
func SwitchInt(id uint32, mode uint32, x []float32, y []float32) {
	switch mode {
	case 0:
		y[id] = x[id]
	case 1, 2:
		y[id] = -x[id]
	default:
		y[id] = 0
	}
}

//gpu:kernel
func SwitchClamp(id uint32, x []float32) {
	v := x[id]
	switch {
	case v < 0:
		v = 0
	case v > 1:
		v = 1
	}
	x[id] = v
}

//gpu:kernel
func SwitchBreak(id uint32, x []uint32) {
	for i := uint32(0); i < 4; i++ {
		switch {
		case x[id] > 100:
			break
		default:
			x[id] *= 2
		}
	}
}

//gpu:kernel
func SwitchTag(id uint32, a uint32, x []uint32) {
	switch v := x[id]; v {
	case a, a + 1:
		x[id] = 0
	case 7:
		x[id] = 1
	}
}
