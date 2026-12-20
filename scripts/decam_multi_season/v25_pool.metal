/* Replace the v23 crop's single sample at stride three. Keep psi and phi
   from one pixel, ranking by signed SNR before the usual per-night cap.
   Ties prefer the centre, then the first valid pixel in raster order. */
if (step == 3) {
    int cx = xs * step, cy = ys * step;
    uint base = perm[gid.z] * uint(h_hi) * uint(w_hi);
    float best = -INFINITY;
    for (int j = -1; j <= 1; ++j) {
        int y = cy + j;
        if (y < 0 || y >= h_hi) continue;
        for (int i = -1; i <= 1; ++i) {
            int x = cx + i;
            if (x < 0 || x >= w_hi) continue;
            uint index = base + uint(y * w_hi + x);
            float a = psi[index], b = phi[index];
            if ((as_type<uint>(a) & 0x7fffffffu) >= 0x7f800000u ||
                as_type<uint>(b) >= 0x7f800000u || !(b > 0.0f)) continue;
            float root = sqrt(b);
            float z = a / root;
            if (z > best || (z == best && i == 0 && j == 0)) {
                best = z;
                f = b;
                p = clamp(a, -cap * root, cap * root);
            }
        }
    }
} else {
    SAMPLE_V23
}
