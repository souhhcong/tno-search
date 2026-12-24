// Stacks along exact orbits, for many peaks at once. The same steps as season_match.c, in windows cut from the maps.
#include <metal_stdlib>
using namespace metal;

constant int K = 32;             // nights of both seasons
constant int FLOATS = 251, INTS = 162;

struct Job {
    device const float *f;       // base[6], rotation[9], cloud[36], alone[36], both[36], time[K], observer[K][3]
    device const int *i;         // first and last night of the peak's season, then x0, y0, width, height, offset of each window
    device const float *base, *rot, *cloud, *alone, *both, *time, *seen;
    device const int *box;
    Job(device const float *floats, device const int *ints, uint n) {
        f = floats + n*FLOATS; i = ints + n*INTS;
        base = f; rot = f + 6; cloud = f + 15; alone = f + 51; both = f + 87; time = f + 123; seen = f + 155;
        box = i + 2;
    }
};

struct Setup { float gm, light, scale, nearest, farthest, left, low; int trials, keep; };

static float stack(thread const Job &j, constant Setup &s, device const uchar *maps, thread const float *o, int from, int to) {
    float a2 = 1 + o[0]*o[0] + o[1]*o[1], r = sqrt(a2)/o[2];
    if (!(o[2] > 0) || r < s.nearest || r > s.farthest) return -1e30f;
    if (o[3]*o[3] + o[4]*o[4] + o[5]*o[5] > 2*s.gm/r*o[2]*o[2]) return -1e30f;
    float pull = s.gm/(r*r*r), sum = 0, norm = 0;
    float3 place = float3(o[0], o[1], 1), speed = float3(o[3], o[4], o[5]);
    float3 east = float3(j.rot[0], j.rot[1], j.rot[2]), north = float3(j.rot[3], j.rot[4], j.rot[5]), towards = float3(j.rot[6], j.rot[7], j.rot[8]);
    for (int k = from; k < to; k++) {
        float3 seen = o[2]*float3(j.seen[3*k], j.seen[3*k+1], j.seen[3*k+2]);
        float t = j.time[k];
        float3 p = place*(1 - .5f*pull*t*t) + speed*t - seen;
        t -= length(p)/(o[2]*s.light);
        p = place*(1 - .5f*pull*t*t) + speed*t - seen;
        float z = s.scale/dot(p, towards);
        device const int *b = j.box + 5*k;
        float x = (s.left - b[0]) - dot(p, east)*z, y = (s.low - b[1]) + dot(p, north)*z;
        if (!(x >= 0 && y >= 0 && x < b[2] - 1 && y < b[3] - 1)) continue;
        int c = int(x), r0 = int(y);
        float u = x - c, v = y - r0;
        device const uchar *map = maps + uint(b[4]), *top = map + r0*b[2] + c, *under = top + b[2];
        float4 q = float4(top[0], top[1], under[0], under[1]);
        if (any(q == 0)) continue;
        float sn = (mix(mix(q.x, q.y, u), mix(q.z, q.w, u), v) - 128)*(1.f/31);
        float root = map[b[2]*b[3] + (int(y + .5f)/2)*(b[2]/2) + int(x + .5f)/2]*(1.f/32);
        sum += sn*root;
        norm += root*root;
    }
    return norm > 0 ? sum/sqrt(norm) : -1e30f;
}

static float climb(thread const Job &j, constant Setup &s, device const uchar *maps, thread float *o, int from, int to, device const float *directions) {
    float best = stack(j, s, maps, o, from, to);
    for (float step = 1; step > .05f; step *= .5f) {
        bool again = true;
        for (int round = 0; again && round < 20; round++) {
            again = false;
            for (int d = 0; d < 12; d++) {
                float v[6], length = d & 1 ? -step : step;
                for (int i = 0; i < 6; i++) v[i] = o[i] + length*directions[6*(d/2)+i];
                float trial = stack(j, s, maps, v, from, to);
                if (trial > best) { best = trial; again = true; for (int i = 0; i < 6; i++) o[i] = v[i]; }
            }
        }
    }
    return best;
}

// Each result is six orbit numbers and a score.
kernel void refine_alone(device const float *floats [[buffer(0)]], device const int *ints [[buffer(1)]], device const uchar *maps [[buffer(2)]],
                         constant Setup &s [[buffer(3)]], device float *start [[buffer(4)]], uint n [[thread_position_in_grid]]) {
    Job j(floats, ints, n);
    float o[6];
    for (int i = 0; i < 6; i++) o[i] = j.base[i];
    float best = climb(j, s, maps, o, j.i[0], j.i[1], j.alone);
    for (int i = 0; i < 6; i++) start[7*n+i] = o[i];
    start[7*n+6] = best;
}

static void step_from(device const float *start, device const float *cloud, device const float *u, thread float *o) {
    for (int i = 0; i < 6; i++) {
        o[i] = start[i];
        for (int k = 0; k < 6; k++) o[i] += cloud[6*i+k]*u[k];
    }
}

kernel void score_trials(device const float *floats [[buffer(0)]], device const int *ints [[buffer(1)]], device const uchar *maps [[buffer(2)]],
                         constant Setup &s [[buffer(3)]], device const float *start [[buffer(4)]], device const float *normals [[buffer(5)]],
                         device float *scores [[buffer(6)]], uint2 at [[thread_position_in_grid]]) {
    Job j(floats, ints, at.y);
    float o[6];
    step_from(start + 7*at.y, j.cloud, normals + 6*at.x, o);
    scores[at.y*uint(s.trials) + at.x] = stack(j, s, maps, o, 0, K);
}

kernel void pick_best(constant Setup &s [[buffer(3)]], device const float *scores [[buffer(6)]], device int *picked [[buffer(7)]],
                      uint n [[thread_position_in_grid]]) {
    float top[64];
    int have = 0;
    device int *id = picked + n*uint(s.keep);
    for (int i = 0; i < s.trials; i++) {
        float v = scores[n*uint(s.trials) + i];
        if (v < -1e29f || (have == s.keep && v <= top[have-1])) continue;
        int k = have < s.keep ? have++ : have - 1;
        for (; k > 0 && top[k-1] < v; k--) { top[k] = top[k-1]; id[k] = id[k-1]; }
        top[k] = v;
        id[k] = i;
    }
    for (; have < s.keep; have++) id[have] = -1;
}

kernel void climb_best(device const float *floats [[buffer(0)]], device const int *ints [[buffer(1)]], device const uchar *maps [[buffer(2)]],
                       constant Setup &s [[buffer(3)]], device const float *start [[buffer(4)]], device const float *normals [[buffer(5)]],
                       device const int *picked [[buffer(7)]], device float *climbed [[buffer(8)]], uint2 at [[thread_position_in_grid]]) {
    Job j(floats, ints, at.y);
    uint n = at.y*uint(s.keep) + at.x;
    int id = picked[n];
    climbed[7*n+6] = -1e30f;
    if (id < 0) return;
    float o[6];
    step_from(start + 7*at.y, j.cloud, normals + 6*id, o);
    float best = climb(j, s, maps, o, 0, K, j.both);
    for (int i = 0; i < 6; i++) climbed[7*n+i] = o[i];
    climbed[7*n+6] = best;
}
