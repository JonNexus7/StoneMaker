// Light transport through a printed stone model, one camera sample per pixel per call.
// Same physics as the simulator fitted to the calibration coupon: isotropic scattering, Fresnel at the surface.
// Materials (mat): 0 air, 1..4. dist: signed distance to the surface in 1/4096 mm, positive inside.
#define NI 1.47f
#define FLOOR .6f
#define PI2 6.2831853f
typedef struct { uint s, c; } R;
static float U(R *r) {                                   // PCG
    uint x = r->s; r->s = x * 747796405u + r->c;
    x = ((x >> ((x >> 28) + 4u)) ^ x) * 277803737u; x ^= x >> 22;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}
static uint hash(uint a) { a ^= a >> 16; a *= 0x7feb352du; a ^= a >> 15; a *= 0x846ca68bu; return a ^ (a >> 16); }
static float3 iso(R *r) { float z = 2 * U(r) - 1, p = PI2 * U(r), s = sqrt(max(0.f, 1 - z * z)); return (float3)(s * cos(p), s * sin(p), z); }
static float fres(float ci, float n1, float n2, float *ct) {
    float e = n1 / n2, s2 = e * e * (1 - ci * ci);
    if (s2 >= 1) { *ct = 0; return 1; }
    *ct = sqrt(1 - s2);
    float rs = (n1 * ci - n2 * *ct) / (n1 * ci + n2 * *ct), rp = (n1 * *ct - n2 * ci) / (n1 * *ct + n2 * ci);
    return .5f * (rs * rs + rp * rp);
}
typedef struct { __global const short *d; __global const uchar *m; int nx, ny, nz; float h; } V;   // grid origin at 0, z up
static float dist(const V *v, float3 p) {
    float3 q = clamp(p / v->h - .5f, (float3)(0.f), (float3)(v->nx - 1.001f, v->ny - 1.001f, v->nz - 1.001f));
    int3 i = convert_int3(q); float3 f = q - convert_float3(i);
    size_t o = ((size_t)i.x * v->ny + i.y) * v->nz + i.z, X = (size_t)v->ny * v->nz, Y = v->nz;
    __global const short *a = v->d + o;
    float c00 = mix((float)a[0], (float)a[1], f.z), c01 = mix((float)a[Y], (float)a[Y + 1], f.z);
    float c10 = mix((float)a[X], (float)a[X + 1], f.z), c11 = mix((float)a[X + Y], (float)a[X + Y + 1], f.z);
    return mix(mix(c00, c01, f.y), mix(c10, c11, f.y), f.x) * (1.f / 4096);
}
static float3 normal(const V *v, float3 p) {             // outward
    float e = v->h;
    return -normalize((float3)(dist(v, p + (float3)(e, 0, 0)) - dist(v, p - (float3)(e, 0, 0)),
                              dist(v, p + (float3)(0, e, 0)) - dist(v, p - (float3)(0, e, 0)),
                              dist(v, p + (float3)(0, 0, e)) - dist(v, p - (float3)(0, 0, e))) + (float3)(0, 0, 1e-7f));
}
static int material(const V *v, float3 p) {
    int3 i = clamp(convert_int3(p / v->h), (int3)(0), (int3)(v->nx - 1, v->ny - 1, v->nz - 1));
    return max(1, (int)v->m[((size_t)i.x * v->ny + i.y) * v->nz + i.z]);
}
// the light: a soft sky, and a large lamp in direction key whose strength is key.w
static float env(float3 d, float amb, float sun, float4 key) {
    float l = max(dot(d, key.xyz), 0.f); l *= l; l *= l; l *= l;     // to the 8th: about as wide as a big softbox nearby
    return (d.z > 0 ? amb + sun * d.z : amb * .75f) + key.w * l;
}
// as it looks mirrored in the stone: the lamp is smaller and as much brighter, which gives crisp highlights
// The side the camera looks from is dark, as in a room or a photo booth, and overhead is brighter for it.
static float mirror_env(float3 d, float3 view, float amb, float sun, float4 key) {
    float dark = 1 - .92f * smoothstep(-.3f, .7f, -dot(d, view));
    return (d.z > 0 ? amb + 2.5f * sun * d.z : amb * .75f) * dark + key.w * (61.f / 9) * pow(max(dot(d, key.xyz), 0.f), 60.f);
}
// march through air from p along d to the model: 1 hit, 0 sky, 2 floor
static int air(const V *v, float3 *p, float3 d) {
    float3 lo = (float3)(v->h), hi = (float3)(v->nx - 1, v->ny - 1, v->nz - 1) * v->h;
    float3 id = 1.f / select(d, (float3)(1e-9f), fabs(d) < 1e-9f), a = (lo - *p) * id, b = (hi - *p) * id, n = fmin(a, b), f = fmax(a, b);
    float t = max(max(n.x, n.y), max(n.z, 0.f)), end = min(f.x, min(f.y, f.z)), fl = d.z < -1e-6f && p->z > 0 ? -p->z / d.z : 1e9f;
    if (t < end)
        for (int i = 0; i < 400 && t < end; i++) {
            float s = -dist(v, *p + d * t);
            if (s < .002f) { if (t >= fl) break; *p += d * t; return 1; }
            t += max(s * .9f, .004f);
        }
    if (fl < 1e8f) { *p += d * fl; return 2; }
    return 0;
}
// the lamp's light on a matt surface with normal n: one shadow ray towards a random spot of the lamp. Far less grain than
// waiting for light to find the lamp by chance. Light leaving the stone has forgotten its direction, so it counts as matt.
static float lamplight(const V *v, float3 p, float3 n, float4 key, R *r) {
    float c = pow(U(r), 1.f / 9), q = sqrt(max(0.f, 1 - c * c)), a = PI2 * U(r);
    float3 x = normalize(fabs(key.z) < .9f ? cross(key.xyz, (float3)(0, 0, 1)) : cross(key.xyz, (float3)(1, 0, 0))), y = cross(key.xyz, x);
    float3 d = key.xyz * c + (x * cos(a) + y * sin(a)) * q;
    float f = dot(d, n);
    if (f <= 0 || d.z <= 0) return 0;
    return air(v, &p, d) == 0 ? key.w * (2.f / 9) * f : 0;
}
// sum: per pixel, the light in red, green and blue, the light steps taken (to report the speed), and how often the camera
// saw the stone rather than the floor or the backdrop, and the light mirrored in the surface
__kernel void sample(__global const short *D, __global const uchar *M, int nx, int ny, int nz, float h,
                     __global const float *opt,            // [channel][material] (absorption, scattering) per mm
                     __constant float *cam,                // eye, forward, right, up; half the view's width and height at 1 mm;
                                                           // the lamp's direction and strength; what an empty floor looks like
                     int W, int H, int pass, float amb, float sun, float bump, float layer, float skin, int core,
                     __global float *sum) {
    int px = get_global_id(0), py = get_global_id(1), at = py * W + px;
    V v = {D, M, nx, ny, nz, h};
    float3 eye = vload3(0, cam), F = vload3(1, cam), Rt = vload3(2, cam), Up = vload3(3, cam);
    float3 mid = (float3)(nx, ny, 0) * h * .5f;
    float size = length((float3)(nx, ny, nz)) * h;
    float4 key = vload4(0, cam + 14);
    float back = cam[18];                                  // the backdrop matches the floor, so there is no edge between them
    float total = 0;
    for (int ch = 0; ch < 3; ch++) {
        R r; r.s = hash(at + 1u) ^ hash(pass * 7919u + 17u); r.c = 2891336453u; U(&r); U(&r);   // the same dice for all three
        float mj = 0;
        for (int k = 0; k < 4; k++) mj = max(mj, opt[ch * 8 + k * 2] + opt[ch * 8 + k * 2 + 1]);
        float X = ((px + U(&r)) / W * 2 - 1) * cam[12], Y = (1 - (py + U(&r)) / H * 2) * cam[13];
        float3 p = eye, d = normalize(F + Rt * X + Up * Y);
        float w = 1, L = 0, lit = 0; int inside = 0, first = 1, counted = 0, mirrored = 0;     // counted: the lamp has been added already
        for (int st = 0; st < 8000; st++) {
            total += 1;
            if (!inside) {
                int hit = air(&v, &p, d);
                if (first && ch == 0 && hit == 1) sum[at * 6 + 4] += 1;
                if (hit == 0) { L = first ? back : env(d, amb, sun, counted ? (float4)(key.xyz, 0) : key); break; }
                if (hit == 2) {                            // the pale floor, which fades into the backdrop far away
                    if (first && U(&r) < smoothstep(.7f, 2.f, length(p - mid) / size)) { L = back; break; }
                    first = 0; mirrored = 1;               // (mirrored: only for what the camera sees directly)
                    w *= FLOOR;
                    if (w < .02f) break;
                    float g = sqrt(U(&r)), a = PI2 * U(&r), q = sqrt(1 - g * g);
                    d = (float3)(q * cos(a), q * sin(a), g); p.z = 1e-3f;
                    lit += w * lamplight(&v, p, (float3)(0, 0, 1), key, &r); counted = 1;
                    continue;
                }
                first = 0;
            }
            float room = dist(&v, p), t = 0; int out = !inside;
            if (inside && core >= 0 && room > skin + .5f) {   // deep in the plain body: jump to a sphere's surface at once
                float ca = opt[ch * 8 + core * 2], cs = opt[ch * 8 + core * 2 + 1], far = room - skin;
                if (far * (ca + cs) > 8.f) {               // light has long forgotten its direction by then
                    float x = far * sqrt(3 * ca * (ca + cs)); w *= x < 1e-2f ? 1.f : x / sinh(x);
                    p += iso(&r) * far; d = iso(&r);
                    if (w < .05f) { if (U(&r) < .2f) w *= 5; else break; }
                    continue;
                }
            }
            if (inside) {
                t = -log(U(&r) + 1e-12f) / mj;
                float gone = 0;
                while (t - gone >= room * .9f) {           // may reach the surface: creep up to it
                    float s = max(room * .9f, .004f); if (gone + s > t) s = t - gone;
                    p += d * s; gone += s; room = dist(&v, p); total += 1;
                    if (room < .002f) { out = 1; break; }
                    if (gone >= t) break;
                }
                if (!out) p += d * (t - gone);
            }
            if (out) {
                float3 n = normal(&v, p), m = n;
                float ph = p.z / layer, hz = sqrt(max(0.f, 1 - n.z * n.z)); ph -= floor(ph);
                float b = bump * (ph * 2 - 1) * hz;         // each printed line is a small lens
                if (hz > 1e-3f) m += b * (float3)(-n.z * n.x / hz, -n.z * n.y / hz, hz);
                m = normalize(m + .05f * ((float3)(U(&r), U(&r), U(&r)) - .5f));
                float c = dot(d, m), ct;
                if (!inside) {
                    float ci = max(-c, 1e-3f), f = fres(ci, 1, NI, &ct);
                    if (!mirrored) {                       // what the camera sees mirrored in the surface: worked out every
                        mirrored = 1;                      // time and kept apart, as so faint a mirror would be hit too rarely
                        float3 e = d - 2 * c * m, q = p + n * .006f; if (dot(e, n) < 0) e -= 2 * dot(e, n) * n;
                        int to = air(&v, &q, e);           // (grey: the same for the three colours)
                        if (ch == 0) sum[at * 6 + 5] += f * (to == 0 ? mirror_env(e, F, amb, sun, key) : to == 2 ? back : .3f * back);
                        w *= 1 - f;
                    } else
                    if (U(&r) < f) { d = d - 2 * c * m; if (dot(d, n) < 0) d -= 2 * dot(d, n) * n; p += n * .006f; counted = 0; continue; }
                    d = normalize(d / NI + (ci / NI - ct) * m); inside = 1; if (dot(d, n) > 0) d -= 2 * dot(d, n) * n; p -= n * .006f;
                } else if (dot(d, n) > 0) {
                    float ci = max(c, 1e-3f), f = fres(ci, NI, 1, &ct);
                    if (U(&r) >= f) { d = normalize(d * NI + (ct - NI * ci) * m); if (dot(d, n) < 0) d -= 2 * dot(d, n) * n; inside = 0; p += n * .006f; lit += w * lamplight(&v, p, n, key, &r); counted = 1; }
                    else { d = d - 2 * c * m; if (dot(d, n) > 0) d -= 2 * dot(d, n) * n; p -= n * .006f; }
                } else p -= n * .006f;
                continue;
            }
            // a voxel's width of dice in the lookup blends the edges between filaments, so veins don't show the grid's steps
            int k = material(&v, p + ((float3)(U(&r), U(&r), U(&r)) - .5f) * h) - 1; float sa = opt[ch * 8 + k * 2], ss = opt[ch * 8 + k * 2 + 1], e = sa + ss;
            if (U(&r) * mj < e) { w *= ss / e; d = iso(&r); if (w < .05f) { if (U(&r) < .2f) w *= 5; else break; } }
        }
        sum[at * 6 + ch] += w * L + lit;
    }
    sum[at * 6 + 3] += total;
}
