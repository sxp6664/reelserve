package dev.reelserve.frontend;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/** Minimal reader for NumPy .npy arrays inside an .npz archive (little-endian, C order). */
public final class Npy {
    public final int[] shape;
    public final float[] data;          // every dtype is converted to float32

    private Npy(int[] shape, float[] data) { this.shape = shape; this.data = data; }

    public int rows() { return shape.length == 0 ? 1 : shape[0]; }
    public int cols() { return shape.length < 2 ? 1 : shape[1]; }

    private static final Pattern DESCR = Pattern.compile("'descr':\\s*'([<>|]?)([a-z])(\\d+)'");
    private static final Pattern ORDER = Pattern.compile("'fortran_order':\\s*(True|False)");
    private static final Pattern SHAPE = Pattern.compile("'shape':\\s*\\(([^)]*)\\)");

    public static Map<String, Npy> loadNpz(Path path) throws IOException {
        Map<String, Npy> out = new HashMap<>();
        try (ZipFile z = new ZipFile(path.toFile())) {
            var entries = z.entries();
            while (entries.hasMoreElements()) {
                ZipEntry e = entries.nextElement();
                String name = e.getName().endsWith(".npy") ? e.getName().substring(0, e.getName().length() - 4) : e.getName();
                try (InputStream in = z.getInputStream(e)) { out.put(name, parse(in.readAllBytes())); }
            }
        }
        return out;
    }

    static Npy parse(byte[] b) throws IOException {
        if ((b[0] & 0xff) != 0x93 || b[1] != 'N' || b[2] != 'U') throw new IOException("not an .npy array");
        int major = b[6];
        ByteBuffer bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN);
        int headerLen, off;
        if (major == 1) { headerLen = bb.getShort(8) & 0xffff; off = 10; } else { headerLen = bb.getInt(8); off = 12; }
        String header = new String(b, off, headerLen, java.nio.charset.StandardCharsets.ISO_8859_1);
        Matcher d = DESCR.matcher(header), o = ORDER.matcher(header), s = SHAPE.matcher(header);
        if (!d.find() || !o.find() || !s.find()) throw new IOException("bad .npy header: " + header);
        if (o.group(1).equals("True")) throw new IOException("fortran order not supported");
        if (d.group(1).equals(">")) throw new IOException("big-endian not supported");
        String[] dims = s.group(1).trim().isEmpty() ? new String[0] : s.group(1).split(",");
        int n = 1; int[] shape = new int[(int) java.util.Arrays.stream(dims).filter(x -> !x.isBlank()).count()];
        int k = 0;
        for (String x : dims) if (!x.isBlank()) { shape[k] = Integer.parseInt(x.trim()); n *= shape[k++]; }
        char kind = d.group(2).charAt(0); int size = Integer.parseInt(d.group(3));
        bb.position(off + headerLen);
        float[] data = new float[n];
        for (int i = 0; i < n; i++) {
            data[i] = switch (kind + "" + size) {
                case "f4" -> bb.getFloat();
                case "f8" -> (float) bb.getDouble();
                case "i8" -> (float) bb.getLong();
                case "i4" -> (float) bb.getInt();
                default -> throw new IOException("dtype not supported: " + kind + size);
            };
        }
        return new Npy(shape, data);
    }
}
