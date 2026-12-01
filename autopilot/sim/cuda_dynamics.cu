#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float PI_F = 3.14159265358979323846f;
constexpr float DEG_F = PI_F / 180.0f;
constexpr float G_F = 9.80665f;
constexpr float RHO0_F = 1.225f;

// Номинальные параметры Cessna 172SP (должны совпадать с AircraftParams)
constexpr float AC_MASS = 1100.0f;
constexpr float AC_IXX = 1350.0f;
constexpr float AC_IYY = 1920.0f;
constexpr float AC_IZZ = 2800.0f;
constexpr float AC_S = 16.17f;
constexpr float AC_B = 10.97f;
constexpr float AC_C = 1.494f;

constexpr float AC_CL0 = 0.307f;
constexpr float AC_CLA = 4.41f;
constexpr float AC_CLDE = 0.43f;
constexpr float AC_CLQ = 3.9f;
constexpr float AC_ALPHA_STALL = 0.28f;

constexpr float AC_CD0 = 0.031f;
constexpr float AC_K_IND = 0.057f;
constexpr float AC_CDB2 = 0.20f;
constexpr float AC_CD_STALL = 1.5f;

constexpr float AC_CYB = -0.31f;
constexpr float AC_CYDR = -0.187f;
constexpr float AC_CYP = -0.037f;
constexpr float AC_CYR = 0.21f;

constexpr float AC_CLB = -0.089f;
constexpr float AC_CLP = -0.47f;
constexpr float AC_CLR = 0.096f;
constexpr float AC_CLDA = 0.178f;
constexpr float AC_CLDR = -0.0147f;

constexpr float AC_CM0 = 0.04f;
constexpr float AC_CMA = -0.89f;
constexpr float AC_CMQ = -12.4f;
constexpr float AC_CMDE = 1.28f;

constexpr float AC_CNB = 0.065f;
constexpr float AC_CNP = -0.03f;
constexpr float AC_CNR = -0.099f;
constexpr float AC_CNDA = -0.053f;
constexpr float AC_CNDR = 0.0657f;

constexpr float AC_MAX_ELEV = 25.0f * DEG_F;
constexpr float AC_MAX_AIL = 17.5f * DEG_F;
constexpr float AC_MAX_RUD = 16.0f * DEG_F;

constexpr float AC_P_MAX = 134000.0f;
constexpr float AC_PROP_EFF = 0.80f;
constexpr float AC_PROP_EFF_LAPSE = 0.10f;
constexpr float AC_V_PROP_REF = 80.0f;
constexpr float AC_T_STATIC_MAX = 2800.0f;
constexpr float AC_V_THRUST_FLOOR = 10.0f;

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float wrap_pi_f(float x) {
    float r = fmodf(x + PI_F, 2.0f * PI_F);
    if (r < 0.0f) r += 2.0f * PI_F;
    return r - PI_F;
}

__device__ __forceinline__ void derivs_device(
    const float s[12],
    const float ctrl[4],
    const float wind[3],
    const float prm[14],
    float v_air_min,
    float out[12]
) {
    float u = s[0], v = s[1], w = s[2];
    float p = s[3], q = s[4], r = s[5];
    float phi = s[6], theta = s[7], psi = s[8];
    float h = s[11];

    float sphi = sinf(phi), cphi = cosf(phi);
    float sth = sinf(theta), cth = cosf(theta);
    float sps = sinf(psi), cps = cosf(psi);

    float wn = wind[0], we = wind[1], wd = wind[2];
    float wbx = cth * cps * wn + cth * sps * we - sth * wd;
    float wby = (sphi * sth * cps - cphi * sps) * wn + (sphi * sth * sps + cphi * cps) * we + sphi * cth * wd;
    float wbz = (cphi * sth * cps + sphi * sps) * wn + (cphi * sth * sps - sphi * cps) * we + cphi * cth * wd;

    float ua = u - wbx, va = v - wby, wa = w - wbz;
    float Va = fmaxf(sqrtf(ua * ua + va * va + wa * wa), v_air_min);
    float alpha = clampf(atan2f(wa, ua), -1.0f, 1.0f);
    float beta = clampf(asinf(clampf(va / Va, -1.0f, 1.0f)), -0.8f, 0.8f);

    float h_cl = clampf(h, 0.0f, 11000.0f);
    float sigma = powf(1.0f - 2.25577e-5f * h_cl, 4.25588f);
    float rho = RHO0_F * sigma;

    // prm: 0:mass, 1:cla, 2:cd0, 3:cma, 4:eff_e, 5:eff_a, 6:eff_r, 7:cnb,
    //      8:cnda, 9:clp, 10:thrust, 11:cm0_off, 12:cmq, 13:cnr
    float de = ctrl[0] * AC_MAX_ELEV * prm[4];
    float da = ctrl[1] * AC_MAX_AIL * prm[5];
    float dr = ctrl[2] * AC_MAX_RUD * prm[6];
    float thr = ctrl[3];

    float k2v = 1.0f / (2.0f * Va);
    float phat = p * AC_B * k2v;
    float qhat = q * AC_C * k2v;
    float rhat = r * AC_B * k2v;

    float abs_a = fabsf(alpha);
    float excess = fmaxf(abs_a - AC_ALPHA_STALL, 0.0f);
    float sgn_a = (alpha > 0.0f) ? 1.0f : ((alpha < 0.0f) ? -1.0f : 0.0f);
    float a_eff = sgn_a * fmaxf(fminf(abs_a, AC_ALPHA_STALL) - 0.6f * excess, 0.0f);

    float CL = AC_CL0 + AC_CLA * prm[1] * a_eff + AC_CLDE * de + AC_CLQ * qhat;
    float CD = AC_CD0 * prm[2] + AC_K_IND * CL * CL + AC_CDB2 * beta * beta + AC_CD_STALL * excess;
    float CY = AC_CYB * beta + AC_CYDR * dr + AC_CYP * phat + AC_CYR * rhat;

    float Cl = AC_CLB * beta + AC_CLP * prm[9] * phat + AC_CLR * rhat + AC_CLDA * da + AC_CLDR * dr;
    float Cm = AC_CM0 + prm[11] + AC_CMA * prm[3] * alpha + AC_CMQ * prm[12] * qhat + AC_CMDE * de;
    float Cn = AC_CNB * prm[7] * beta + AC_CNP * phat + AC_CNR * prm[13] * rhat + AC_CNDA * prm[8] * da + AC_CNDR * dr;

    float qS = 0.5f * rho * Va * Va * AC_S;
    float Lift = qS * CL;
    float Drag = qS * CD;
    float Side = qS * CY;

    float pwr_lapse = clampf(1.1324f * sigma - 0.1324f, 0.1f, 1.0f);
    float advance_ratio = clampf(Va / AC_V_PROP_REF, 0.0f, 1.5f);
    float eta = fmaxf(AC_PROP_EFF * (1.0f - AC_PROP_EFF_LAPSE * advance_ratio * advance_ratio),
                      0.55f * AC_PROP_EFF);
    float t_avail = fminf(eta * AC_P_MAX * pwr_lapse / fmaxf(Va, AC_V_THRUST_FLOOR), AC_T_STATIC_MAX);
    float T = thr * t_avail * prm[10];

    float ca = cosf(alpha), sa = sinf(alpha);
    float Fx = -Drag * ca + Lift * sa + T;
    float Fy = Side;
    float Fz = -Drag * sa - Lift * ca;

    float m_scale = prm[0];
    float mass = AC_MASS * m_scale;
    float Ixx = AC_IXX * m_scale;
    float Iyy = AC_IYY * m_scale;
    float Izz = AC_IZZ * m_scale;

    float Lm = qS * AC_B * Cl;
    float Mm = qS * AC_C * Cm;
    float Nm = qS * AC_B * Cn;

    out[0] = r * v - q * w - G_F * sth + Fx / mass;
    out[1] = p * w - r * u + G_F * cth * sphi + Fy / mass;
    out[2] = q * u - p * v + G_F * cth * cphi + Fz / mass;

    out[3] = (Lm - (Izz - Iyy) * q * r) / Ixx;
    out[4] = (Mm - (Ixx - Izz) * p * r) / Iyy;
    out[5] = (Nm - (Iyy - Ixx) * p * q) / Izz;

    float cth_safe = fmaxf(cth, 1e-3f);
    out[6] = p + (sth / cth_safe) * (q * sphi + r * cphi);
    out[7] = q * cphi - r * sphi;
    out[8] = (q * sphi + r * cphi) / cth_safe;

    out[9] = u * cth * cps + v * (sphi * sth * cps - cphi * sps) + w * (cphi * sth * cps + sphi * sps);
    out[10] = u * cth * sps + v * (sphi * sth * sps + cphi * cps) + w * (cphi * sth * sps - sphi * cps);
    out[11] = u * sth - v * sphi * cth - w * cphi * cth; // -Vd = dh/dt
}

// 64 потока на блок дают 32 блока уже при N=2048: ядро занимает больше SM
// P100, чем прежние 16 блоков по 128 потоков. Для N>=8192 это тем более важно.
__global__ void __launch_bounds__(64, 8) rk4_step_kernel(
    int N,
    float* __restrict__ state,
    float* __restrict__ act,
    const float* __restrict__ tau,
    const float* __restrict__ wind_mean,
    float* __restrict__ wind_turb,
    const float* __restrict__ gust_sigma,
    const float* __restrict__ prm,
    const float* __restrict__ action,
    const float* __restrict__ wind_noise,
    bool* __restrict__ diverged,
    float dt,
    float gust_tau_s,
    float v_air_min,
    float max_body_speed,
    float max_body_rate
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Загружаем приводы и обновляем лаг первого порядка
    const float* act_in = action + i * 4;
    float a0 = clampf(act_in[0], -1.0f, 1.0f);
    float a1 = clampf(act_in[1], -1.0f, 1.0f);
    float a2 = clampf(act_in[2], -1.0f, 1.0f);
    float a3 = 0.5f * (clampf(act_in[3], -1.0f, 1.0f) + 1.0f);

    float ctrl[4];
    float* act_ptr = act + i * 4;
    const float* tau_ptr = tau + i * 4;
    float tgt[4] = {a0, a1, a2, a3};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float k = fminf(dt / tau_ptr[j], 1.0f);
        float c_val = act_ptr[j] + (tgt[j] - act_ptr[j]) * k;
        ctrl[j] = c_val;
        act_ptr[j] = c_val;
    }

    // Обновление ветра (процесс ОУ)
    float ou_a = dt / gust_tau_s;
    float ou_scale = gust_sigma[i] * sqrtf(2.0f * ou_a);
    float* wt_ptr = wind_turb + i * 3;
    const float* wm_ptr = wind_mean + i * 3;
    const float* wn_ptr = wind_noise + i * 3;
    float wind[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        float tin = wn_ptr[j] * ou_scale * (j == 2 ? 0.5f : 1.0f);
        float wt_new = wt_ptr[j] * (1.0f - ou_a) + tin;
        wt_ptr[j] = wt_new;
        wind[j] = wm_ptr[j] + wt_new;
    }

    // Загрузка параметров и состояния в регистры
    float p_loc[14];
    const float* p_ptr = prm + i * 14;
    #pragma unroll
    for (int j = 0; j < 14; ++j) p_loc[j] = p_ptr[j];

    float s[12];
    float* s_ptr = state + i * 12;
    #pragma unroll
    for (int j = 0; j < 12; ++j) s[j] = s_ptr[j];

    float k1[12], k2[12], k3[12], k4[12], s_tmp[12];

    derivs_device(s, ctrl, wind, p_loc, v_air_min, k1);

    #pragma unroll
    for (int j = 0; j < 12; ++j) s_tmp[j] = s[j] + 0.5f * dt * k1[j];
    derivs_device(s_tmp, ctrl, wind, p_loc, v_air_min, k2);

    #pragma unroll
    for (int j = 0; j < 12; ++j) s_tmp[j] = s[j] + 0.5f * dt * k2[j];
    derivs_device(s_tmp, ctrl, wind, p_loc, v_air_min, k3);

    #pragma unroll
    for (int j = 0; j < 12; ++j) s_tmp[j] = s[j] + dt * k3[j];
    derivs_device(s_tmp, ctrl, wind, p_loc, v_air_min, k4);

    bool bad = false;
    float dt6 = dt / 6.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        float val = s[j] + dt6 * (k1[j] + 2.0f * k2[j] + 2.0f * k3[j] + k4[j]);
        if (!isfinite(val)) {
            bad = true;
            val = isnan(val) ? 0.0f : (val > 0.0f ? 1e4f : -1e4f);
        }
        s[j] = val;
    }

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (fabsf(s[j]) > max_body_speed) bad = true;
        s[j] = clampf(s[j], -max_body_speed, max_body_speed);
    }
    #pragma unroll
    for (int j = 3; j < 6; ++j) {
        if (fabsf(s[j]) > max_body_rate) bad = true;
        s[j] = clampf(s[j], -max_body_rate, max_body_rate);
    }

    s[6] = wrap_pi_f(s[6]);
    s[8] = wrap_pi_f(s[8]);
    s[7] = clampf(s[7], -PI_F * 0.5f + 0.01f, PI_F * 0.5f - 0.01f);

    #pragma unroll
    for (int j = 0; j < 12; ++j) s_ptr[j] = s[j];
    diverged[i] = bad;
}

} // namespace

extern "C" void rk4_step_cuda(
    int N,
    void* state,
    void* act,
    const void* tau,
    const void* wind_mean,
    void* wind_turb,
    const void* gust_sigma,
    const void* prm,
    const void* action,
    const void* wind_noise,
    void* diverged,
    float dt,
    float gust_tau_s,
    float v_air_min,
    float max_body_speed,
    float max_body_rate,
    void* stream_ptr
) {
    if (N <= 0) return;
    int threads = 64;
    int blocks = (N + threads - 1) / threads;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    rk4_step_kernel<<<blocks, threads, 0, stream>>>(
        N,
        static_cast<float*>(state),
        static_cast<float*>(act),
        static_cast<const float*>(tau),
        static_cast<const float*>(wind_mean),
        static_cast<float*>(wind_turb),
        static_cast<const float*>(gust_sigma),
        static_cast<const float*>(prm),
        static_cast<const float*>(action),
        static_cast<const float*>(wind_noise),
        static_cast<bool*>(diverged),
        dt,
        gust_tau_s,
        v_air_min,
        max_body_speed,
        max_body_rate
    );
}
