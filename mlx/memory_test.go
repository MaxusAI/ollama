package mlx

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestSetWiredLimitRejectsOversizeWithoutChangingLimit(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		// The wired limit and MaxRecommendedWorkingSetSize are Metal
		// concepts; on CUDA the device info carries neither, so a GPU
		// guard admits a backend that cannot answer the question.
		if !MetalIsAvailable() {
			t.Skip("wired limits are Metal-only")
		}
		if err := checkWiredLimitRejectsOversize(); err != nil {
			t.Fatal(err)
		}
	})
}

func TestResourceLimit(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		if limit, err := ResourceLimit(); err != nil || limit <= 0 {
			t.Fatalf("ResourceLimit() = %d, %v", limit, err)
		}
	})
}

func checkWiredLimitRejectsOversize() (err error) {
	maxRecommended, err := MaxRecommendedWorkingSetSize()
	if err != nil {
		return err
	}
	if maxRecommended == math.MaxInt {
		return errors.New("recommended working set cannot be exceeded by an int")
	}

	previous, err := SetWiredLimit(maxRecommended)
	if err != nil {
		return err
	}
	defer func() {
		if _, restoreErr := SetWiredLimit(previous); restoreErr != nil {
			err = errors.Join(err, fmt.Errorf("restore wired limit: %w", restoreErr))
		}
	}()

	if _, err := SetWiredLimit(maxRecommended + 1); err == nil {
		return errors.New("SetWiredLimit accepted a limit above the recommended working set")
	}

	current, err := SetWiredLimit(maxRecommended)
	if err != nil {
		return err
	}
	if current != maxRecommended {
		return fmt.Errorf("wired limit after rejected update = %d, want %d", current, maxRecommended)
	}

	a := FromValues([]float32{1, 2, 3, 4}, 2, 2)
	b := Matmul(a, a)
	Eval(b)
	if got, want := b.Floats(), []float32{7, 10, 15, 22}; !slices.Equal(got, want) {
		return fmt.Errorf("evaluation after rejected update = %v, want %v", got, want)
	}
	return nil
}

// SetCacheLimit must bound the RETAINED CACHE and nothing else. The distinction
// this asserts is the one memory.go's doc comment is written to defend, and it
// is undefendable by review alone: mlx_set_cache_limit and mlx_set_memory_limit
// have identical Go-side signatures, so swapping one for the other compiles,
// keeps every existing test green, and silently converts a cache bound into a
// cap on total allocation.
//
// A round-trip on SetCacheLimit alone cannot catch that -- both C calls return
// the previous value and would round-trip identically. Cross-checking the
// memory limit does: it must be untouched.
func TestSetCacheLimitLeavesTheMemoryLimitAlone(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !GPUIsAvailable() {
			t.Skip("MLX GPU not available")
		}
		if err := checkCacheLimitDoesNotTouchMemoryLimit(); err != nil {
			t.Fatal(err)
		}
	})
}

func checkCacheLimitDoesNotTouchMemoryLimit() (err error) {
	before, err := MemoryLimit()
	if err != nil {
		return err
	}

	previous, err := SetCacheLimit(1 << 20)
	if err != nil {
		return err
	}
	defer func() {
		if _, restoreErr := SetCacheLimit(previous); restoreErr != nil && err == nil {
			err = fmt.Errorf("restoring cache limit %d: %w", previous, restoreErr)
		}
	}()

	after, err := MemoryLimit()
	if err != nil {
		return err
	}
	if after != before {
		return fmt.Errorf("SetCacheLimit moved the MEMORY limit %d -> %d; it must bound the retained cache only", before, after)
	}
	return nil
}

// The guard is unreachable through parseCacheLimit, which cannot produce a
// negative, but SetCacheLimit is exported and the C call takes a size_t -- a
// negative would wrap to an enormous unsigned value and silently uncap the
// cache. Cheap to pin, and it needs no GPU.
func TestSetCacheLimitRejectsNegative(t *testing.T) {
	if _, err := SetCacheLimit(-1); err == nil {
		t.Fatal("expected a negative cache limit to be refused before reaching the C call")
	}
}

func TestMeasurePeakMemoryPreservesReportingPeak(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !GPUIsAvailable() {
			t.Skip("GPU allocator counters required")
		}
		ResetPeakMemory()
		before := ActiveMemory()
		large := MeasurePeakMemory(func() {
			Scoped(func() { Eval(Zeros(DTypeFloat32, 4096)) })
		})
		DefaultStream().Synchronize()
		if large <= before {
			t.Fatal("fixture did not allocate")
		}
		small := MeasurePeakMemory(func() {
			Scoped(func() { Eval(Zeros(DTypeFloat32, 4)) })
		})
		if small >= large {
			t.Fatalf("small interval peak %d must be below %d", small, large)
		}
		if got := PeakMemory(); got != large {
			t.Fatalf("cumulative peak = %d, want %d", got, large)
		}
		DefaultStream().Synchronize()
		ResetPeakMemory()
		if got := PeakMemory(); got >= large {
			t.Fatalf("reset kept prior interval peak: %d", got)
		}
	})
}
