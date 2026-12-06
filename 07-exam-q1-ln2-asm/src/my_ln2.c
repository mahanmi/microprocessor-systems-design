
typedef double v4d __attribute__((vector_size(32)));

double my_ln2(long long int n)
{
    printf("\n### Mahan Majlesi & 402170516 ###\n");

    long long int half = n / 2;

    register v4d K0     asm("ymm0") = (v4d){1.0, 2.0, 3.0, 4.0};
    register v4d SUM    asm("ymm1") = (v4d){0.0, 0.0, 0.0, 0.0};
    register v4d FOUR   asm("ymm2") = (v4d){4.0, 4.0, 4.0, 4.0};
    register v4d EIGHT  asm("ymm3") = (v4d){8.0, 8.0, 8.0, 8.0};
    register v4d TWELVE asm("ymm4") = (v4d){12.0, 12.0, 12.0, 12.0};
    register v4d ONE    asm("ymm5") = (v4d){1.0, 1.0, 1.0, 1.0};
    register v4d SIXTEEN asm("ymm6") = (v4d){16.0, 16.0, 16.0, 16.0};

    long long int m;
    for (m = 1; m + 15 <= half; m += 16)
    {
        __asm__ volatile(
            /* Ka=K0, Kb=K0+4, Kc=K0+8, Kd=K0+12 (independent, off persistent K0) */
            "vmovapd %[k0], %%ymm7\n\t"
            "vaddpd %[four], %[k0], %%ymm8\n\t"
            "vaddpd %[eight], %[k0], %%ymm9\n\t"
            "vaddpd %[twelve], %[k0], %%ymm10\n\t"
            "vaddpd %[sixteen], %[k0], %[k0]\n\t"   /* K0 += 16, ready for next rep */

            /* Da..Dd = (2*K)*(2*K-1), leaf denominators, fully independent */
            "vaddpd %%ymm7, %%ymm7, %%ymm11\n\t"
            "vsubpd %[one], %%ymm11, %%ymm12\n\t"
            "vmulpd %%ymm12, %%ymm11, %%ymm7\n\t"

            "vaddpd %%ymm8, %%ymm8, %%ymm11\n\t"
            "vsubpd %[one], %%ymm11, %%ymm12\n\t"
            "vmulpd %%ymm12, %%ymm11, %%ymm8\n\t"

            "vaddpd %%ymm9, %%ymm9, %%ymm11\n\t"
            "vsubpd %[one], %%ymm11, %%ymm12\n\t"
            "vmulpd %%ymm12, %%ymm11, %%ymm9\n\t"

            "vaddpd %%ymm10, %%ymm10, %%ymm11\n\t"
            "vsubpd %[one], %%ymm11, %%ymm12\n\t"
            "vmulpd %%ymm12, %%ymm11, %%ymm10\n\t"

            /* level 1: combine (Da,Db) and (Dc,Dd) symbolically, no divide yet */
            "vaddpd %%ymm8, %%ymm7, %%ymm11\n\t"   /* Na = Da+Db */
            "vmulpd %%ymm8, %%ymm7, %%ymm12\n\t"   /* Ma = Da*Db */
            "vaddpd %%ymm10, %%ymm9, %%ymm13\n\t"  /* Nc = Dc+Dd */
            "vmulpd %%ymm10, %%ymm9, %%ymm14\n\t"  /* Mc = Dc*Dd */

            /* level 2: combine the two pairs into one fraction, still no divide */
            "vmulpd %%ymm14, %%ymm11, %%ymm15\n\t"       /* Na*Mc */
            "vfmadd231pd %%ymm13, %%ymm12, %%ymm15\n\t"  /* + Ma*Nc -> N_final */
            "vmulpd %%ymm14, %%ymm12, %%ymm7\n\t"        /* M_final = Ma*Mc (reuse ymm7) */

            /* single division for all 4 leaves (16 half-pairs across 4 lanes) */
            "vdivpd %%ymm7, %%ymm15, %%ymm15\n\t"
            "vaddpd %%ymm15, %[sum], %[sum]\n\t"

            : [k0] "+x"(K0), [sum] "+x"(SUM)
            : [four] "x"(FOUR), [eight] "x"(EIGHT), [twelve] "x"(TWELVE),
              [one] "x"(ONE), [sixteen] "x"(SIXTEEN)
            : "ymm7", "ymm8", "ymm9", "ymm10",
              "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
        );
    }

    double s = SUM[0] + SUM[1] + SUM[2] + SUM[3];

    /* leftover pairs that didn't fill a full 16-wide block */
    long long int k;
    for (k = m; k <= half; k++)
        s += 1.0 / ((2.0 * k - 1.0) * (2.0 * k));

    if (n & 1)
        s += 1.0 / (double)n;

    return s;
}
