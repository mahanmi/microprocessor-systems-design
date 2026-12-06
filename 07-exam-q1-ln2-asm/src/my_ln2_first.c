
typedef double v4d __attribute__((vector_size(32)));

double my_ln2(long long int n)
{

    printf("\n### Mahan Majlesi & 402170516 ###\n");

    /* pair terms: 1/(2m-1) - 1/(2m) = 1/((2m-1)(2m)), same series, half the divisions */
    long long int half = n / 2;

    v4d acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0}, acc3 = {0, 0, 0, 0};
    v4d acc4 = {0, 0, 0, 0}, acc5 = {0, 0, 0, 0}, acc6 = {0, 0, 0, 0}, acc7 = {0, 0, 0, 0};

    /* a = 2m-1, b = 2m for lanes m=1..4; a1..a7/b1..b7 are just the +8, +16... offsets of a0/b0 */
    v4d a0 = {1, 3, 5, 7}, b0 = {2, 4, 6, 8};
    v4d a1 = a0 + 8,  b1 = b0 + 8;
    v4d a2 = a0 + 16, b2 = b0 + 16;
    v4d a3 = a0 + 24, b3 = b0 + 24;
    v4d a4 = a0 + 32, b4 = b0 + 32;
    v4d a5 = a0 + 40, b5 = b0 + 40;
    v4d a6 = a0 + 48, b6 = b0 + 48;
    v4d a7 = a0 + 56, b7 = b0 + 56;

    register long long int m;
    for (m = 1; m + 31 <= half; m += 32)
    {

        /* 8 independent accumulators -> divisions below can overlap, no shared dep chain */
        acc0 += 1.0 / (a0 * b0);
        acc1 += 1.0 / (a1 * b1);
        acc2 += 1.0 / (a2 * b2);
        acc3 += 1.0 / (a3 * b3);
        acc4 += 1.0 / (a4 * b4);
        acc5 += 1.0 / (a5 * b5);
        acc6 += 1.0 / (a6 * b6);
        acc7 += 1.0 / (a7 * b7);

        /* advance by a constant stride instead of rebuilding a/b from m each time */
        a0 += 64.0; b0 += 64.0;
        a1 += 64.0; b1 += 64.0;
        a2 += 64.0; b2 += 64.0;
        a3 += 64.0; b3 += 64.0;
        a4 += 64.0; b4 += 64.0;
        a5 += 64.0; b5 += 64.0;
        a6 += 64.0; b6 += 64.0;
        a7 += 64.0; b7 += 64.0;
    }

    double s = acc0[0] + acc0[1] + acc0[2] + acc0[3]
             + acc1[0] + acc1[1] + acc1[2] + acc1[3]
             + acc2[0] + acc2[1] + acc2[2] + acc2[3]
             + acc3[0] + acc3[1] + acc3[2] + acc3[3]
             + acc4[0] + acc4[1] + acc4[2] + acc4[3]
             + acc5[0] + acc5[1] + acc5[2] + acc5[3]
             + acc6[0] + acc6[1] + acc6[2] + acc6[3]
             + acc7[0] + acc7[1] + acc7[2] + acc7[3];

    register long long int k;
    for (k = m; k <= half; k++)
        s += 1.0 / ((2.0 * k - 1.0) * (2.0 * k));

    if (n & 1)
        s += 1.0 / (double)n;

    return s;
}
