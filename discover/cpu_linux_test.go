package discover

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/format"
)

// A 128 GiB host with a small UMA carve-out, as /proc/meminfo reports it
// inside a container: /proc is not namespaced, so MemTotal is the host's.
const hostMeminfo = `MemTotal:       131072000 kB
MemFree:        100000000 kB
MemAvailable:   120000000 kB
Buffers:          1000000 kB
Cached:          10000000 kB
SwapTotal:        8000000 kB
SwapFree:         8000000 kB
`

func writeCgroupFiles(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// TestCgroupLimitKeepsHostTotal pins the split the scheduler's iGPU carve-out
// rule depends on: a cgroup memory limit replaces TotalMemory and FreeMemory,
// but HostTotalMemory stays the host's MemTotal. Were the limit to leak into
// HostTotalMemory, a GTT-shared iGPU larger than the limit would be read as a
// dedicated carve-out and lose its clamp to system free memory.
func TestCgroupLimitKeepsHostTotal(t *testing.T) {
	host, err := parseMeminfo(strings.NewReader(hostMeminfo))
	if err != nil {
		t.Fatal(err)
	}
	const hostTotal = 131072000 * format.KibiByte
	if host.TotalMemory != hostTotal || host.HostTotalMemory != hostTotal {
		t.Fatalf("meminfo totals = %d/%d, want both %d", host.TotalMemory, host.HostTotalMemory, uint64(hostTotal))
	}
	if want := uint64(120000000 * format.KibiByte); host.FreeMemory != want {
		t.Fatalf("FreeMemory = %d, want MemAvailable %d", host.FreeMemory, want)
	}

	t.Run("memory limit set", func(t *testing.T) {
		const limit = 16 * format.GibiByte
		const used = 2 * format.GibiByte
		dir := writeCgroupFiles(t, map[string]string{
			"memory.max":     "17179869184\n",
			"memory.current": "2147483648\n",
		})
		got := getCPUMemByCgroups(host, dir)
		if got.TotalMemory != limit {
			t.Errorf("TotalMemory = %d, want cgroup limit %d", got.TotalMemory, uint64(limit))
		}
		if got.FreeMemory != limit-used {
			t.Errorf("FreeMemory = %d, want limit-current %d", got.FreeMemory, uint64(limit-used))
		}
		if got.HostTotalMemory != hostTotal {
			t.Errorf("HostTotalMemory = %d, want host MemTotal %d", got.HostTotalMemory, uint64(hostTotal))
		}
	})

	t.Run("no memory limit", func(t *testing.T) {
		// cgroup v2 writes "max" when no limit is set.
		dir := writeCgroupFiles(t, map[string]string{
			"memory.max":     "max\n",
			"memory.current": "2147483648\n",
		})
		got := getCPUMemByCgroups(host, dir)
		if got.TotalMemory != hostTotal || got.HostTotalMemory != hostTotal {
			t.Errorf("totals = %d/%d, want both host MemTotal %d", got.TotalMemory, got.HostTotalMemory, uint64(hostTotal))
		}
	})

	t.Run("no cgroup files", func(t *testing.T) {
		got := getCPUMemByCgroups(host, t.TempDir())
		if got != host {
			t.Errorf("got %+v, want unchanged %+v", got, host)
		}
	})
}

// TestGetSystemInfoReportsHostTotal guards the plumbing from discover to the
// scheduler. If GetSystemInfo stops copying HostTotalMemory, the carve-out rule
// sees an unknown host total and clamps every integrated GPU again, including
// real carve-outs such as gfx1151's 96 GiB.
func TestGetSystemInfoReportsHostTotal(t *testing.T) {
	info := GetSystemInfo()
	t.Logf("TotalMemory=%s HostTotalMemory=%s FreeMemory=%s",
		format.HumanBytes2(info.TotalMemory), format.HumanBytes2(info.HostTotalMemory), format.HumanBytes2(info.FreeMemory))
	if info.HostTotalMemory == 0 {
		t.Fatalf("GetSystemInfo().HostTotalMemory = 0; TotalMemory = %d", info.TotalMemory)
	}
}
