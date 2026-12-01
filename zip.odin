package o3d

import "core:archive"
import "core:archive/zip"
import "core:strings"

// The formats that are ZIP archives (3MF, USDZ), held in memory and read
// with core:archive/zip: its members as a table, found by path ignoring
// case (OPC part names); stored ones borrowed from the archive's bytes
// (USDZ's layers, stored and aligned for that), others decompressed by zip,
// which checks their CRC, into the temp allocator.
@(private)
Zip_Archive :: struct {
	reader:  zip.Reader,
	bytes:   []u8,
	entries: []Zip_Entry,
}

@(private)
Zip_Error :: enum u8 {
	None,
	Data_Too_Short,
	Not_Zip,
	Corrupt_Zip,
}

@(private)
Zip_Entry :: struct {
	name:     string, // its path; lasts until zip_close
	handle:   archive.Handle,
	size:     int, // its bytes, uncompressed
	// Where its bytes are in the archive when stored as they are, or -1
	// when zip has to decompress them.
	in_place: int,
}

// Reads `bytes`' central directory into `z`, in the temp allocator; `z`
// borrows `bytes` until `zip_close`.
@(private)
zip_open :: proc(z: ^Zip_Archive, bytes: []u8) -> Zip_Error {
	if err := zip.open_from_bytes(&z.reader, bytes, allocator = context.temp_allocator); err != nil {
		#partial switch e in err {
		case archive.Zip_Error:
			#partial switch e {
			case .End_Not_Found:
				return .Not_Zip
			case .Truncated:
				return .Data_Too_Short
			}
		}
		return .Corrupt_Zip
	}
	z.bytes = bytes
	list := make([dynamic]Zip_Entry, 0, zip.info(&z.reader).member_count, context.temp_allocator)
	it := zip.iterator_create(&z.reader)
	defer zip.iterator_destroy(&it)
	for fi in zip.iterate(&it) {
		if fi.type != .Regular || !fi.supported {
			continue
		}
		e := zip.current_entry(&it)
		in_place := -1
		if e.method == .Store && !fi.encrypted && e.data_offset >= 0 && fi.compressed_size == fi.size {
			in_place = int(e.data_offset)
		}
		append(&list, Zip_Entry{name = fi.path, handle = fi.handle, size = int(fi.size), in_place = in_place})
	}
	if _, ierr := zip.iterator_error(&it); ierr != nil {
		zip.close(&z.reader)
		return .Corrupt_Zip
	}
	z.entries = list[:]
	return .None
}

@(private)
zip_close :: proc(z: ^Zip_Archive) {
	zip.close(&z.reader)
	z^ = {}
}

// The member at `path`, ignoring case and a leading `/` (false: none).
@(private)
zip_find :: proc(z: ^Zip_Archive, path: string) -> (Zip_Entry, bool) {
	clean := trim_archive_path(path)
	if clean == "" {
		return {}, false
	}
	for e in z.entries {
		if strings.equal_fold(e.name, clean) {
			return e, true
		}
	}
	return {}, false
}

// `e`'s bytes: borrowed from the archive when stored, else decompressed and
// checked into the temp allocator (false: they are not what the archive
// says).
@(private)
zip_extract :: proc(z: ^Zip_Archive, e: Zip_Entry) -> (data: []u8, ok: bool) {
	if e.in_place >= 0 {
		return z.bytes[e.in_place:][:e.size], true
	}
	out := make([dynamic]u8, context.temp_allocator)
	if non_zero_reserve(&out, e.size) != nil {
		return nil, false
	}
	if zip.extract_to_dynamic(&z.reader, e.handle, &out) != nil {
		return nil, false
	}
	return out[:], true
}

@(private)
trim_archive_path :: #force_inline proc "contextless" (p: string) -> string {
	s := p
	for len(s) > 0 && (s[0] == '/' || s[0] == '\\') {
		s = s[1:]
	}
	return s
}

// The bytes of the member at `path` (zip_find, then zip_extract).
@(private)
zip_read :: proc(z: ^Zip_Archive, path: string) -> (data: []u8, ok: bool) {
	e := zip_find(z, path) or_return
	return zip_extract(z, e)
}
