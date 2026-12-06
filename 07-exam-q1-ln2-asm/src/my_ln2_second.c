
typedef double v4d __attribute__((vector_size(32)));

double my_ln2(long long int n)
{

    printf("\n### Mahan Majlesi & 402170516 ###\n");

    long long int half = n / 2;

    v4d acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0}, acc3 = {0, 0, 0, 0};
    v4d acc4 = {0, 0, 0, 0}, acc5 = {0, 0, 0, 0}, acc6 = {0, 0, 0, 0}, acc7 = {0, 0, 0, 0};

    /* each lane owns 4 consecutive terms ending at x: 1/(x-3)-1/(x-2)+1/(x-1)-1/x
       = 1/((x-3)(x-2)) + 1/((x-1)x) = (a+b)/(a*b) -> one divide per 4 terms */
    v4d x0 = {4, 8, 12, 16};
    v4d x1 = x0 + 16, x2 = x0 + 32, x3 = x0 + 48;
    v4d x4 = x0 + 64, x5 = x0 + 80, x6 = x0 + 96, x7 = x0 + 112;

    v4d xx, a, b;

    register long long int m;
    for (m = 1; m + 63 <= half; m += 64)
    {

        /* 8 independent accumulators -> divisions below can overlap, no shared dep chain */
        xx = x0 * x0;
        b = xx - x0;
        a = xx - 5.0 * x0 + 6.0;
        acc0 += (a + b) / (a * b);

        xx = x1 * x1;
        b = xx - x1;
        a = xx - 5.0 * x1 + 6.0;
        acc1 += (a + b) / (a * b);

        xx = x2 * x2;
        b = xx - x2;
        a = xx - 5.0 * x2 + 6.0;
        acc2 += (a + b) / (a * b);

        xx = x3 * x3;
        b = xx - x3;
        a = xx - 5.0 * x3 + 6.0;
        acc3 += (a + b) / (a * b);

        xx = x4 * x4;
        b = xx - x4;
        a = xx - 5.0 * x4 + 6.0;
        acc4 += (a + b) / (a * b);

        xx = x5 * x5;
        b = xx - x5;
        a = xx - 5.0 * x5 + 6.0;
        acc5 += (a + b) / (a * b);

        xx = x6 * x6;
        b = xx - x6;
        a = xx - 5.0 * x6 + 6.0;
        acc6 += (a + b) / (a * b);

        xx = x7 * x7;
        b = xx - x7;
        a = xx - 5.0 * x7 + 6.0;
        acc7 += (a + b) / (a * b);

        /* advance by a constant stride (128 terms per iteration) */
        x0 += 128.0;
        x1 += 128.0;
        x2 += 128.0;
        x3 += 128.0;
        x4 += 128.0;
        x5 += 128.0;
        x6 += 128.0;
        x7 += 128.0;
    }

    double s = acc0[0] + acc0[1] + acc0[2] + acc0[3] + acc1[0] + acc1[1] + acc1[2] + acc1[3] + acc2[0] + acc2[1] + acc2[2] + acc2[3] + acc3[0] + acc3[1] + acc3[2] + acc3[3] + acc4[0] + acc4[1] + acc4[2] + acc4[3] + acc5[0] + acc5[1] + acc5[2] + acc5[3] + acc6[0] + acc6[1] + acc6[2] + acc6[3] + acc7[0] + acc7[1] + acc7[2] + acc7[3];

    /* leftover pairs: 1/(2k-1) - 1/(2k) = 1/((2k-1)(2k)) */
    register long long int k;
    for (k = m; k <= half; k++)
        s += 1.0 / ((2.0 * k - 1.0) * (2.0 * k));

    if (n & 1)
        s += 1.0 / (double)n;

    return s;
}
