// Draws GPU-vs-software parity cases (o3d/parity PARITY_CASES) and backend
// checks (`external`, `jobs`, `depth`, `depth_image`) on `sdlgpu` (default) or
// `oplatgpu` (`-oplat`).
//
//     odin run tools/gpu_check -collection:deps=.. [-- [-oplat] [-light] [-compare baseline.txt] [-no-validation] [out_dir]]
//
// With `out_dir`, each drawn case's frames are saved as <case>.gpu.png and
// <case>.software.png. With `-light`, the resolved RGBA16F light target before
// output/post passes and the software renderer's `Software.frame` are also
// saved as raw little-endian `[4]f32` files (<case>.gpu.light.f32 and
// <case>.software.light.f32, `width * height * 16` bytes). With `-compare`, an
// earlier run's saved output is the baseline: a case more than MAX_PSNR_DROP dB
// below its baseline PSNR fails, as does a non-skipped case or check it lists
// that this run lacks. Under `-oplat`, cases containing ShaderMaterials (out of
// scope for oplatgpu pending the material API) are skipped cleanly and listed.
package o3d_gpu_check

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import image "deps:oicut/image"

import oplat "../../oplatgpu"
import parity "../../parity"
import sdlgpu "../../sdlgpu"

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
	use_oplat, dump_light, no_validation := false, false, false
	for i := 1; i < len(os.args); i += 1 {
		arg := os.args[i]
		if arg == "-compare" && i + 1 < len(os.args) {
			compare = os.args[i + 1]
			i += 1
		} else if arg == "-oplat" {
			use_oplat = true
		} else if arg == "-light" {
			dump_light = true
		} else if arg == "-no-validation" {
			no_validation = true
		} else if strings.has_prefix(arg, "-") || dir != "" {
			fmt.eprintln("usage: gpu_check [-oplat] [-light] [-compare baseline.txt] [-no-validation] [out_dir]")
			os.exit(1)
		} else {
			dir = arg
		}
	}
	if dump_light && dir == "" {
		fmt.eprintln("gpu_check: -light requires out_dir")
		os.exit(1)
	}
	if dir != "" {
		_ = os.make_directory(dir)
	}
	base, raw := load_baseline(compare)
	defer delete(base)
	defer delete(raw)

	g_sdl: sdlgpu.GPU
	g_oplat: oplat.GPU
	if use_oplat {
		if err := oplat.init(&g_oplat, nil, debug = !no_validation); err != nil {
			fmt.eprintln("gpu_check: no GPU device:", err)
			os.exit(1)
		}
	} else {
		if err := sdlgpu.init(&g_sdl); err != nil {
			fmt.eprintln("gpu_check: no GPU device:", err)
			os.exit(1)
		}
	}
	defer if use_oplat {
		oplat.destroy(&g_oplat)
	} else {
		sdlgpu.destroy(&g_sdl)
	}

	failed := 0
	checked := 0
	skipped: [dynamic]string
	defer delete(skipped)

	for c in parity.PARITY_CASES {
		psnr: f64
		gpu_px, cpu_px: []u8
		gpu_light, cpu_light: [][4]f32
		case_skipped: bool
		err: string
		gp_l := &gpu_light if dump_light else nil
		cp_l := &cpu_light if dump_light else nil
		if use_oplat {
			psnr, gpu_px, cpu_px, case_skipped, err = oplat.parity_check(&g_oplat, c, gp_l, cp_l)
		} else {
			psnr, gpu_px, cpu_px, err = sdlgpu.parity_check(&g_sdl, c, gp_l, cp_l)
		}
		defer delete(gpu_px)
		defer delete(cpu_px)
		defer delete(gpu_light)
		defer delete(cpu_light)

		if case_skipped {
			if c.name in base {
				delete_key(&base, c.name)
			}
			append(&skipped, c.name)
			fmt.printf("%-18s SKIP  uses ShaderMaterial (out of scope)\n", c.name)
			continue
		}

		checked += 1
		base_psnr, in_base := base[c.name]
		if in_base {
			delete_key(&base, c.name)
		}
		switch {
		case err != "":
			fmt.printf("%-18s FAIL  %s\n", c.name, err)
			failed += 1
		case psnr <= parity.PARITY_MIN_PSNR:
			fmt.printf("%-18s FAIL  PSNR %.1f dB (needs more than %d)\n", c.name, psnr, parity.PARITY_MIN_PSNR)
			failed += 1
		case in_base && base_psnr >= 0 && base_psnr - psnr > MAX_PSNR_DROP:
			fmt.printf("%-18s FAIL  PSNR %.1f dB (baseline %.1f dB, drop %.1f > %.0f dB)\n", c.name, psnr, base_psnr, base_psnr - psnr, MAX_PSNR_DROP)
			failed += 1
		case in_base && base_psnr >= 0:
			fmt.printf("%-18s ok    PSNR %.1f dB (baseline %.1f dB, %+.1f dB)\n", c.name, psnr, base_psnr, psnr - base_psnr)
		case:
			fmt.printf("%-18s ok    PSNR %.1f dB\n", c.name, psnr)
		}
		if dir != "" && err == "" {
			for px, i in ([2][]u8{gpu_px, cpu_px}) {
				image.write_png(fmt.tprintf("%s/%s.%s.png", dir, c.name, "gpu" if i == 0 else "software"), px, c.width, c.height)
			}
			if dump_light {
				for l, i in ([2][][4]f32{gpu_light, cpu_light}) {
					path := fmt.tprintf("%s/%s.%s.light.f32", dir, c.name, "gpu" if i == 0 else "software")
					if os.write_entire_file(path, slice.to_bytes(l)) != nil {
						fmt.eprintfln("gpu_check: cannot write %q", path)
						failed += 1
					}
				}
			}
		}
	}

	Check :: struct {
		name, ok, err: string,
	}
	checks := [4]Check {
		{"external", "bound = uploaded, unbound = no map", oplat.external_check(&g_oplat) if use_oplat else sdlgpu.external_check(&g_sdl)},
		{"jobs", "prepared, recorded = rendered", oplat.jobs_check(&g_oplat) if use_oplat else sdlgpu.jobs_check(&g_sdl)},
		{"depth", "GPU depth = software depth", oplat.depth_check(&g_oplat) if use_oplat else sdlgpu.depth_check(&g_sdl)},
		{"depth_image", "GPU depth image = software's", oplat.depth_image_check(&g_oplat) if use_oplat else sdlgpu.depth_image_check(&g_sdl)},
	}
	for c in checks {
		checked += 1
		delete_key(&base, c.name)
		if c.err != "" {
			fmt.printf("%-18s FAIL  %s\n", c.name, c.err)
			failed += 1
		} else {
			fmt.printf("%-18s ok    %s\n", c.name, c.ok)
		}
	}
	for name in base {
		fmt.printf("%-18s FAIL  missing from run\n", name)
		failed += 1
		checked += 1
	}

	validation_failed := false
	if use_oplat {
		val_errs := g_oplat.device.validation_errors
		fmt.printf("validation_errors: %d\n", val_errs)
		validation_failed = !no_validation && val_errs > 0
	}
	if len(skipped) > 0 {
		fmt.printf("skipped %d ShaderMaterial cases: %s\n", len(skipped), strings.join(skipped[:], ", ", context.temp_allocator))
		fmt.printf("%d of %d cases match (%d skipped)\n", checked - failed, checked, len(skipped))
	} else {
		fmt.printf("%d of %d cases match\n", checked - failed, checked)
	}
	if failed > 0 || validation_failed {
		os.exit(1)
	}
}
