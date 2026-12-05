package o3d

import "base:runtime"
import "core:slice"
import "core:strings"

// A loaded model with the tables its load filled, for `model_append`.
Model_Source :: struct {
	model:    ^Model,
	geos:     ^Geometries,
	textures: ^Textures,
}

// Appends the sources' geometry and textures to `geos` and `textures` and
// gives each source's model, in `merged` (one a source, the caller's), as
// a model of those tables: a copy with the same nodes, meshes, materials
// and animations at the same places, its geometries and textures the
// appended ones. For a host that keeps each loaded model with tables of
// its own (a cache entry) and draws many from one set.
//
// Everything a source's tables hold is appended, in its order, so an id
// there is the same id plus what the destination held (the primitives'
// keys are not: `primitive` makes the destination's own). Each
// destination table grows once for all the sources, and stays the
// caller's to add to. The sources are only read and stay valid; the
// merged models are the caller's (`model_destroy`), allocated with
// `context.allocator`. False, with nothing changed, when `merged` is not
// one a source, a source is one of the destination's tables, or the
// tables together pass what their rows can address.
model_append :: proc(geos: ^Geometries, textures: ^Textures, sources: []Model_Source, merged: []Model) -> bool {
	if len(merged) != len(sources) {
		return false
	}
	// What the sources add, table by table.
	room: struct {
		vertices, skin_vertices, morph_deltas, indices, curve_words, curve_sets, geometries: int,
		texels, hdr_texels, textures:                                                        int,
	}
	for s in sources {
		if s.model == nil || s.geos == nil || s.textures == nil || s.geos == geos || s.textures == textures {
			return false
		}
		room.vertices += len(s.geos.vertices)
		room.skin_vertices += len(s.geos.skin_vertices)
		room.morph_deltas += len(s.geos.morph_deltas)
		room.indices += len(s.geos.indices)
		room.curve_words += len(s.geos.curve_words)
		room.curve_sets += len(s.geos.curve_sets)
		room.geometries += len(s.geos.list)
		room.texels += len(s.textures.texels)
		room.hdr_texels += len(s.textures.hdr_texels)
		room.textures += len(s.textures.list)
	}
	// Rows hold u32 places (a curve table's entry 31 bits), ids below the
	// scene's bit.
	LIMIT :: int(max(u32))
	if len(geos.vertices) + room.vertices > LIMIT ||
	   len(geos.skin_vertices) + room.skin_vertices > LIMIT ||
	   len(geos.morph_deltas) + room.morph_deltas > LIMIT ||
	   len(geos.indices) + room.indices > LIMIT ||
	   len(geos.curve_words) + room.curve_words >= int(CURVE_EVEN_ODD) ||
	   len(geos.list) + room.geometries >= int(SCENE_GEO_BIT) ||
	   len(textures.texels) + room.texels > LIMIT ||
	   len(textures.hdr_texels) + room.hdr_texels > LIMIT ||
	   len(textures.list) + room.textures > LIMIT {
		return false
	}
	table_reserve(&geos.vertices, room.vertices)
	table_reserve(&geos.skin_vertices, room.skin_vertices)
	table_reserve(&geos.morph_deltas, room.morph_deltas)
	table_reserve(&geos.indices, room.indices)
	table_reserve(&geos.curve_words, room.curve_words)
	table_reserve(&geos.curve_sets, room.curve_sets)
	table_reserve(&geos.list, room.geometries)
	table_reserve(&textures.texels, room.texels)
	table_reserve(&textures.hdr_texels, room.hdr_texels)
	table_reserve(&textures.list, room.textures)
	// A table has a generation from its first entry on (a curve set is one).
	if room.geometries + room.curve_sets > 0 {
		generation_take(&geos.generation)
	}
	if room.textures > 0 {
		generation_take(&textures.generation)
	}

	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	maps := make([dynamic]uintptr, context.temp_allocator)
	texture_id_offsets(type_info_of(Material), 0, &maps)

	for s, si in sources {
		// Where this source's rows land: what each place and id moves by.
		at := struct {
			vertex, skin, morph, index, word, texel, hdr_texel: u32,
			geometry:                                           Geometry_Id,
			texture:                                            Texture_Id,
		} {
			vertex    = u32(len(geos.vertices)),
			skin      = u32(len(geos.skin_vertices)),
			morph     = u32(len(geos.morph_deltas)),
			index     = u32(len(geos.indices)),
			word      = u32(len(geos.curve_words)),
			texel     = u32(len(textures.texels)),
			hdr_texel = u32(len(textures.hdr_texels)),
			geometry  = Geometry_Id(len(geos.list)),
			texture   = Texture_Id(len(textures.list)),
		}
		first_set, first_geometry, first_texture := len(geos.curve_sets), len(geos.list), len(textures.list)
		append(&geos.vertices, ..s.geos.vertices[:])
		append(&geos.skin_vertices, ..s.geos.skin_vertices[:])
		append(&geos.morph_deltas, ..s.geos.morph_deltas[:])
		append(&geos.indices, ..s.geos.indices[:])
		append(&geos.curve_words, ..s.geos.curve_words[:])
		append(&geos.curve_sets, ..s.geos.curve_sets[:])
		append(&geos.list, ..s.geos.list[:])
		append(&textures.texels, ..s.textures.texels[:])
		append(&textures.hdr_texels, ..s.textures.hdr_texels[:])
		append(&textures.list, ..s.textures.list[:])

		for &set in geos.curve_sets[first_set:] {
			set.first_word += at.word
		}
		for &geo in geos.list[first_geometry:] {
			geo.first_vertex += at.vertex
			geo.first_index += at.index
			if geo.skinned {
				geo.first_skin += at.skin
			}
			if geo.morph_targets > 0 {
				geo.first_morph += at.morph
			}
			if geo.mode == .Curves {
				// Its table, an entry a quad: each its set's first word.
				geo.curve_table += at.word
				for &entry in geos.curve_words[geo.curve_table:][:geo.vertex_count / 4] {
					entry += at.word
				}
			}
		}
		for &tex in textures.list[first_texture:] {
			moved := at.hdr_texel if tex.hdr else at.texel
			tex.first_texel += moved
			for &mip in tex.mips[:tex.levels] {
				mip += moved
			}
			if tex.env_radiance != 0 {
				tex.env_radiance += at.texture
			}
			if tex.env_irradiance != 0 {
				tex.env_irradiance += at.texture
			}
		}

		m := model_clone(s.model)
		for &p in m.primitives {
			if p.geometry != 0 && p.geometry < SCENE_GEO_BIT {
				p.geometry += at.geometry
			}
			for offset in maps {
				if id := (^Texture_Id)(uintptr(&p.material) + offset); id^ != 0 {
					id^ += at.texture
				}
			}
		}
		merged[si] = m
	}
	return true
}

// A model's own copy of `m`, without its poses (made on first use).
@(private = "file")
model_clone :: proc(m: ^Model) -> (c: Model) {
	c.meshes = slice.clone_to_dynamic(m.meshes[:])
	c.primitives = slice.clone_to_dynamic(m.primitives[:])
	c.lights = slice.clone_to_dynamic(m.lights[:])
	c.skins = slice.clone_to_dynamic(m.skins[:])
	c.skin_joints = slice.clone_to_dynamic(m.skin_joints[:])
	c.inverse_bind = slice.clone_to_dynamic(m.inverse_bind[:])
	c.mesh_weights = slice.clone_to_dynamic(m.mesh_weights[:])
	c.node_weights = slice.clone_to_dynamic(m.node_weights[:])
	c.animations = slice.clone_to_dynamic(m.animations[:])
	c.channels = slice.clone_to_dynamic(m.channels[:])
	c.times = slice.clone_to_dynamic(m.times[:])
	c.values = slice.clone_to_dynamic(m.values[:])
	c.morph_values = slice.clone_to_dynamic(m.morph_values[:])
	c.unsupported_extension = strings.clone(m.unsupported_extension)

	reserve(&c.nodes, len(m.nodes))
	for i in 0 ..< len(m.nodes) {
		node := m.nodes[i]
		node.name = strings.clone(node.name)
		append(&c.nodes, node)
	}
	for &a in c.animations {
		a.name = strings.clone(a.name)
	}
	reserve(&c.material_names, len(m.material_names))
	for name in m.material_names {
		append(&c.material_names, strings.clone(name))
	}
	reserve(&c.warnings, len(m.warnings))
	for w in m.warnings {
		append(&c.warnings, strings.clone(w))
	}
	// The unique target names are the meshes' own strings, in the order
	// they first come.
	reserve(&c.mesh_target_names, len(m.mesh_target_names))
	reserve(&c.target_names, len(m.target_names))
	for name in m.mesh_target_names {
		cloned := strings.clone(name) if len(name) > 0 else ""
		append(&c.mesh_target_names, cloned)
		if len(cloned) > 0 && !slice.contains(c.target_names[:], cloned) {
			append(&c.target_names, cloned)
		}
	}
	return
}

// Where a type holds texture ids, as offsets from its start: found from
// the type, so a map added to Material is moved with the others.
@(private = "file")
texture_id_offsets :: proc(info: ^runtime.Type_Info, base: uintptr, offsets: ^[dynamic]uintptr) {
	if info.id == Texture_Id {
		append(offsets, base)
		return
	}
	#partial switch v in runtime.type_info_base(info).variant {
	case ^runtime.Type_Info_Struct:
		for i in 0 ..< int(v.field_count) {
			texture_id_offsets(v.types[i], base + v.offsets[i], offsets)
		}
	case ^runtime.Type_Info_Array:
		for i in 0 ..< v.count {
			texture_id_offsets(v.elem, base + uintptr(i * v.elem_size), offsets)
		}
	case ^runtime.Type_Info_Enumerated_Array:
		for i in 0 ..< v.count {
			texture_id_offsets(v.elem, base + uintptr(i * v.elem_size), offsets)
		}
	}
}
