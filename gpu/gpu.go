package gpu

import (
	"cmp"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"slices"
	"sync"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/naga/ir"
	"github.com/gogpu/naga/wgsl"
	"github.com/gogpu/wgpu"
)

const maxWorkgroups = 65535

var ErrNoDevice = errors.New("gpu: no device available")

type Scalar interface {
	~float32 | ~uint32 | ~int32
}

func Bytes[T Scalar](s []T) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*4)
}

func Bits[T Scalar](v T) uint32 { return *(*uint32)(unsafe.Pointer(&v)) }

var (
	mu        sync.Mutex
	kernels   []*Kernel
	getDevice = sync.OnceValues(func() (*wgpu.Device, error) {
		instance, err := wgpu.CreateInstance(nil)
		if err != nil {
			return nil, fmt.Errorf("%w: %w", ErrNoDevice, err)
		}
		adapter, err := instance.RequestAdapter(nil)
		if err != nil {
			return nil, fmt.Errorf("%w: %w", ErrNoDevice, err)
		}
		device, err := adapter.RequestDevice(nil)
		if err != nil {
			return nil, fmt.Errorf("%w: %w", ErrNoDevice, err)
		}
		return device, nil
	})
)

func Init() error {
	mu.Lock()
	defer mu.Unlock()
	device, err := getDevice()
	if err != nil {
		return err
	}
	var errs []error
	for _, k := range kernels {
		if err := k.build(device); err != nil {
			errs = append(errs, fmt.Errorf("gpu: %s: %w", k.path, err))
		}
	}
	return errors.Join(errs...)
}

type Kernel struct {
	shaders fs.FS
	path    string

	workgroupSize uint32
	writes        []bool
	layout        *wgpu.BindGroupLayout
	pipeline      *wgpu.ComputePipeline
	group         *wgpu.BindGroup
	uniform       *wgpu.Buffer
	storage       []*wgpu.Buffer
	staging       []*wgpu.Buffer
	params        []byte
}

func NewKernel(shaders fs.FS, path string) *Kernel {
	k := &Kernel{shaders: shaders, path: path}
	mu.Lock()
	kernels = append(kernels, k)
	mu.Unlock()
	return k
}

func (k *Kernel) Run(threads int, scalars []uint32, buffers ...[]byte) error {
	if threads <= 0 {
		return nil
	}
	if uint64(threads) > math.MaxUint32 {
		return fmt.Errorf("gpu: %s: %d threads exceed the uint32 range", k.path, threads)
	}
	mu.Lock()
	defer mu.Unlock()
	device, err := getDevice()
	if err != nil {
		return err
	}
	if err := k.build(device); err != nil {
		return fmt.Errorf("gpu: %s: %w", k.path, err)
	}
	if err := k.run(device, uint32(threads), scalars, buffers); err != nil {
		return fmt.Errorf("gpu: %s: %w", k.path, err)
	}
	return nil
}

func (k *Kernel) build(device *wgpu.Device) error {
	if k.pipeline != nil {
		return nil
	}
	src, err := fs.ReadFile(k.shaders, k.path)
	if err != nil {
		return err
	}
	m, _, err := wgsl.Parse(string(src), wgsl.ParseOptions{})
	if err != nil {
		return err
	}
	i := slices.IndexFunc(m.EntryPoints, func(e ir.EntryPoint) bool { return e.Stage == ir.StageCompute })
	if i < 0 {
		return errors.New("shader has no compute entry point")
	}
	entry := m.EntryPoints[i]

	bound := slices.DeleteFunc(slices.Clone(m.GlobalVariables), func(v ir.GlobalVariable) bool { return v.Binding == nil })
	slices.SortFunc(bound, func(a, b ir.GlobalVariable) int { return cmp.Compare(a.Binding.Binding, b.Binding.Binding) })
	var writes []bool
	var entries []gputypes.BindGroupLayoutEntry
	for _, v := range bound {
		typ := gputypes.BufferBindingTypeUniform
		if v.Space == ir.SpaceStorage {
			write := v.Access.Contains(ir.StorageAccessStore)
			writes = append(writes, write)
			typ = gputypes.BufferBindingTypeReadOnlyStorage
			if write {
				typ = gputypes.BufferBindingTypeStorage
			}
		}
		entries = append(entries, gputypes.BindGroupLayoutEntry{
			Binding:    v.Binding.Binding,
			Visibility: wgpu.ShaderStageCompute,
			Buffer:     &gputypes.BufferBindingLayout{Type: typ},
		})
	}

	module, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{Label: k.path, WGSL: string(src)})
	if err != nil {
		return err
	}
	layout, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: k.path, Entries: entries})
	if err != nil {
		return err
	}
	pipelineLayout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label:            k.path,
		BindGroupLayouts: []*wgpu.BindGroupLayout{layout},
	})
	if err != nil {
		return err
	}
	pipeline, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{
		Label:      k.path,
		Layout:     pipelineLayout,
		Module:     module,
		EntryPoint: entry.Name,
	})
	if err != nil {
		return err
	}
	k.workgroupSize, k.writes, k.layout, k.pipeline = entry.Workgroup[0], writes, layout, pipeline
	k.storage = make([]*wgpu.Buffer, len(writes))
	k.staging = make([]*wgpu.Buffer, len(writes))
	return nil
}

func (k *Kernel) run(device *wgpu.Device, threads uint32, scalars []uint32, buffers [][]byte) error {
	if len(buffers) != len(k.writes) {
		return fmt.Errorf("shader has %d slice parameters, got %d", len(k.writes), len(buffers))
	}
	queue := device.Queue()

	k.params = binary.LittleEndian.AppendUint32(k.params[:0], threads)
	for _, s := range scalars {
		k.params = binary.LittleEndian.AppendUint32(k.params, s)
	}
	for len(k.params)%16 != 0 {
		k.params = append(k.params, 0)
	}

	rebind := k.group == nil
	var resized bool
	var err error
	if k.uniform, resized, err = fit(device, k.uniform, len(k.params), wgpu.BufferUsageUniform|wgpu.BufferUsageCopyDst); err != nil {
		return err
	}
	rebind = rebind || resized
	if err := queue.WriteBuffer(k.uniform, 0, k.params); err != nil {
		return err
	}
	for i, data := range buffers {
		if len(data) == 0 {
			return fmt.Errorf("slice parameter %d is empty", i+1)
		}
		usage := wgpu.BufferUsageStorage | wgpu.BufferUsageCopyDst
		if k.writes[i] {
			usage |= wgpu.BufferUsageCopySrc
			if k.staging[i], _, err = fit(device, k.staging[i], len(data), wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst); err != nil {
				return err
			}
		}
		if k.storage[i], resized, err = fit(device, k.storage[i], len(data), usage); err != nil {
			return err
		}
		rebind = rebind || resized
		if err := queue.WriteBuffer(k.storage[i], 0, data); err != nil {
			return err
		}
	}

	if rebind {
		if k.group != nil {
			k.group.Release()
		}
		entries := []wgpu.BindGroupEntry{{Binding: 0, Buffer: k.uniform, Size: k.uniform.Size()}}
		for i, buf := range k.storage {
			entries = append(entries, wgpu.BindGroupEntry{Binding: uint32(i + 1), Buffer: buf, Size: buf.Size()})
		}
		if k.group, err = device.CreateBindGroup(&wgpu.BindGroupDescriptor{Label: k.path, Layout: k.layout, Entries: entries}); err != nil {
			return err
		}
	}

	encoder, err := device.CreateCommandEncoder(nil)
	if err != nil {
		return err
	}
	pass, err := encoder.BeginComputePass(nil)
	if err != nil {
		return err
	}
	groups := (threads + k.workgroupSize - 1) / k.workgroupSize
	x := min(groups, maxWorkgroups)
	pass.SetPipeline(k.pipeline)
	pass.SetBindGroup(0, k.group, nil)
	pass.Dispatch(x, (groups+x-1)/x, 1)
	if err := pass.End(); err != nil {
		return err
	}
	for i, data := range buffers {
		if k.writes[i] {
			encoder.CopyBufferToBuffer(k.storage[i], 0, k.staging[i], 0, uint64(len(data)))
		}
	}
	commands, err := encoder.Finish()
	if err != nil {
		return err
	}
	if _, err := queue.Submit(commands); err != nil {
		return err
	}

	for i, data := range buffers {
		if k.writes[i] {
			if err := readBack(k.staging[i], data); err != nil {
				return err
			}
		}
	}
	return nil
}

func fit(device *wgpu.Device, buf *wgpu.Buffer, size int, usage gputypes.BufferUsage) (*wgpu.Buffer, bool, error) {
	if buf != nil && buf.Size() == uint64(size) {
		return buf, false, nil
	}
	if buf != nil {
		buf.Release()
	}
	buf, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: uint64(size), Usage: usage})
	return buf, true, err
}

func readBack(buf *wgpu.Buffer, dst []byte) error {
	size := uint64(len(dst))
	if err := buf.Map(context.Background(), wgpu.MapModeRead, 0, size); err != nil {
		return err
	}
	r, err := buf.MappedRange(0, size)
	if err == nil {
		copy(dst, r.Bytes())
	}
	return errors.Join(err, buf.Unmap())
}
