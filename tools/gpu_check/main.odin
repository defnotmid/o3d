// Draws every GPU-vs-software parity case (o3d/sdlgpu PARITY_CASES) with
// both renderers on the main thread and compares them by PSNR, then the
// external texture and prepared jobs checks (sdlgpu external_check,
// jobs_check): the check
// for backends `odin test` cannot reach, such as Metal, whose SDL driver
// needs the main thread. Exits 1 if a case fails or no GPU device opens.
//
//     odin run tools/gpu_check -collection:deps=.. [-- [-compare baseline.txt] [out_dir]]
//
// With `out_dir`, each case's frames are saved as <case>.gpu.png and
// <case>.software.png. With `-compare`, an earlier run's output on the same
// device (saved as printed) is the baseline: a case more than MAX_PSNR_DROP
// dB below its PSNR there fails, as does a case or check it lists that this
// run lacks.
package o3d_gpu_check

import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import image "deps:oicut/image"

import gpu "../../sdlgpu"

MAX_PSNR_DROP :: 3.0

load_baseline :: proc(path: string) -> (base: map[string]f64, raw: string) {
	if path == "" {
		return
	}
	data, err := os.read_entire_file(path, context.allocator)
	if err != nil {
		fmt.eprintfln("gpu_check: cannot read %q: %v", path, err)
		os.exit(1)
	}
	raw, base = string(data), make(map[string]f64)
	it := raw
	for line in strings.split_lines_iterator(&it) {
		f := strings.fields(line, context.temp_allocator)
		if len(f) < 2 || f[1] != "ok" {
			continue
		}
		if len(f) >= 4 && f[2] == "PSNR" {
			if v, ok := strconv.parse_f64(f[3]); ok {
				base[f[0]] = v
			}
		} else {
			base[f[0]] = -1
		}
	}
	if len(base) == 0 {
		fmt.eprintfln("gpu_check: baseline %q has no entries", path)
		os.exit(1)
	}
	return
}

main :: proc() {
	dir, compare := "", ""
	for i := 1; i < len(os.args); i += 1 {
		arg := os.args[i]
		if arg == "-compare" && i + 1 < len(os.args) {
			compare = os.args[i + 1]
			i += 1
		} else if strings.has_prefix(arg, "-") || dir != "" {
			fmt.eprintln("usage: gpu_check [-compare baseline.txt] [out_dir]")
			os.exit(1)
		} else {
			dir = arg
		}
	}
	base, raw := load_baseline(compare)
	defer delete(base)
	defer delete(raw)
	g: gpu.GPU
	if err := gpu.init(&g); err != nil {
		fmt.eprintln("gpu_check: no GPU device:", err)
		os.exit(1)
	}
	defer gpu.destroy(&g)
	failed := 0
	for c in gpu.PARITY_CASES {
		psnr, gpu_px, cpu_px, err := gpu.parity_check(&g, c)
		defer delete(gpu_px)
		defer delete(cpu_px)
		base_psnr, in_base := base[c.name]
		if in_base {
			delete_key(&base, c.name)
		}
		switch {
		case err != "":
			fmt.printf("%-12s FAIL  %s\n", c.name, err)
			failed += 1
		case psnr <= gpu.PARITY_MIN_PSNR:
			fmt.printf("%-12s FAIL  PSNR %.1f dB (needs more than %d)\n", c.name, psnr, gpu.PARITY_MIN_PSNR)
			failed += 1
		case in_base && base_psnr >= 0 && base_psnr - psnr > MAX_PSNR_DROP:
			fmt.printf("%-12s FAIL  PSNR %.1f dB (baseline %.1f dB, drop %.1f > %.0f dB)\n", c.name, psnr, base_psnr, base_psnr - psnr, MAX_PSNR_DROP)
			failed += 1
		case in_base && base_psnr >= 0:
			fmt.printf("%-12s ok    PSNR %.1f dB (baseline %.1f dB, %+.1f dB)\n", c.name, psnr, base_psnr, psnr - base_psnr)
		case:
			fmt.printf("%-12s ok    PSNR %.1f dB\n", c.name, psnr)
		}
		if dir != "" && err == "" {
			for px, i in ([2][]u8{gpu_px, cpu_px}) {
				image.write_png(fmt.tprintf("%s/%s.%s.png", dir, c.name, "gpu" if i == 0 else "software"), px, c.width, c.height)
			}
		}
	}
	Check :: struct {
		name, ok: string,
		run:      proc(g: ^gpu.GPU) -> string,
	}
	checks := [?]Check{{"external", "bound = uploaded, unbound = no map", gpu.external_check}, {"jobs", "prepared, recorded = rendered", gpu.jobs_check}, {"depth", "GPU depth = software depth", gpu.depth_check}, {"depth_image", "GPU depth image = software's", gpu.depth_image_check}}
	for c in checks {
		delete_key(&base, c.name)
		if err := c.run(&g); err != "" {
			fmt.printf("%-12s FAIL  %s\n", c.name, err)
			failed += 1
		} else {
			fmt.printf("%-12s ok    %s\n", c.name, c.ok)
		}
	}
	for name in base {
		fmt.printf("%-12s FAIL  missing from run\n", name)
		failed += 1
	}
	total := len(gpu.PARITY_CASES) + len(checks) + len(base)
	fmt.printf("%d of %d cases match\n", total - failed, total)
	if failed > 0 {
		os.exit(1)
	}
}
