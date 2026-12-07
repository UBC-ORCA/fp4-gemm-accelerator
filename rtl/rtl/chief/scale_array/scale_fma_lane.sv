`timescale 1ns / 1ps

/*
    E4M3-scaled tile FMA into a BF16 accumulator, one lane, on one DSP48E2.

        result = RNE_bf16( acc_in + tile * 2^-MAC_ARRAY_ACC_M * as * ws )

    The product is exact; the only rounding is the final RNE to BF16.
    Numbers below are for the default parameters (E4M3, 13-bit tile).

    Frame (the DSP P register, FRAME_W = 40 bits). Frame bit j weighs
    2^(j + ea + ew - FRAME_EXP_BIAS), ea/ew the biased E4M3 exponents
    (subnormals as 1).

        product M = Ma*Mb*tile (signed) on A/D/B, LSB at frame bit PAD_R_W (9),
                    |M| < 2^(PAD_R_W + M_MAG_W) = 2^29
        bf16 value X = {1, mant} on C, shifted by
                    shamt = E_BF16 - E_As - E_Ws - SHIFT_ADJ_CONST
                    (X's LSB lands on frame bit shamt - STICKY_PAD_W)
          shamt >= MAX_SHIFT (39) : |M| < ulp(X)/4, result = acc_in  (bypass)
          MIN_SHIFT .. 38         : C = X shifted; bits below frame bit 0
                                    -> sticky (x_st)
          shamt < MIN_SHIFT (0)   : C = 0, x_st = (X != 0)

        PAD_R_W = BF16_M + 2: whenever X is cut below frame bit 0,
        |X| < 2^7 and |M| >= 2^9, so |P| > 2^8: the guard bit stays inside
        the frame and the cut part of X only ever acts as sticky.

    Signs: P = C + (sub ? -M : M), sub = sign(acc_in) ^ sign(as) ^ sign(ws)
           (the tile sign is inside M), result sign = sign(P) ^ sign(acc_in).

    Normalize + round without negating P (ones' complement):
        x   = P ^ {sign}; grp = leading nonzero 8-bit group of x
        win = P[8grp+8 : 8grp-8]                 (17 bits)
        f   = leading one of x in win[15:8]      (0..7)
        q = P[p+1 : p-7], g = P[p-8], st = |P[p-9:0] | x_st,  p = 8grp+7-f
        rnd = g & (st | q[0])                    RNE on the signed floor value
        |result significand| = (q ^ s) + (rnd ^ s)      (128 .. 256)
        exp = p + ea + ew + EXP_ADJ_CONST (+1 when the significand is 256)

    Pipeline (LATENCY = 4):
      S0 precond (comb) -> S1 DSP A/B/C/D regs -> S2 M reg -> S3 P reg
         -> postcond (comb) -> S4 output reg
*/

package scale_fma_pkg;
    import chief_pkg::*;
    import scale_unit_pkg::*;

    /* DSP48E2 C and P port widths (A/B/D widths come from scale_unit_pkg) */
    localparam int DSP_CW = 48;
    localparam int DSP_PW = 48;

    localparam int E4M3_BIAS = IEEE_EXP_BIAS(E4M3_E);
    localparam int BF16_BIAS = IEEE_EXP_BIAS(BF16_E);

    /*
        Right padding: zero bits below the product M in the frame.
        BF16_M + 2 keeps the guard bit inside the frame (see header).
    */
    localparam int PAD_R_W = BF16_M + 2;

    /* Magnitude bits of the signed product M = Ma * Mb * tile */
    localparam int M_MAG_W = M_WIDTH - 1;

    /* Frame bit 0 weighs 2^(E_As + E_Ws - FRAME_EXP_BIAS) */
    localparam int FRAME_EXP_BIAS = 2 * E4M3_BIAS + M_POINT_OFFSET + PAD_R_W;

    /*
        Sticky window: bf16 mantissa bits that can fall below frame bit 0
        when the bf16 value is shifted in at the minimum shift.
    */
    localparam int STICKY_PAD_W = BF16_M + 1;

    /*
        Shift window for the bf16 value. At MIN_SHIFT its LSB sits
        STICKY_PAD_W bits below frame bit 0; from MAX_SHIFT on, the
        product is below ulp(bf16)/4 and the bf16 value is passed through.
    */
    localparam int MIN_SHIFT = 0;
    localparam int MAX_SHIFT = STICKY_PAD_W + PAD_R_W + M_MAG_W + 2;
    localparam int SHAMT_W   = $clog2(MAX_SHIFT);

    /*
        Shift adjustment constant for the shift amount calculation,
        already accounts for the biases:

        Shift amount = E_BF16 - E_As - E_Ws - SHIFT_ADJ_CONST
    */
    localparam int SHIFT_ADJ_CONST = BF16_BIAS + BF16_M - FRAME_EXP_BIAS
                                   - STICKY_PAD_W;

    /* Signed exponent difference width */
    localparam int C_EXP_W = BF16_E + 3;

    /* Aligned bf16 value on the C port: |C| < 2^C_FRAME_W */
    localparam int C_FRAME_W = MAX_SHIFT - STICKY_PAD_W + BF16_M;

    /*
        Result exponent adjustment, already accounts for the biases:

        E_result = (leading one frame bit) + E_As + E_Ws + EXP_ADJ_CONST
    */
    localparam int EXP_ADJ_CONST = BF16_BIAS - FRAME_EXP_BIAS;

    /*
        P frame: |P| < 2^C_FRAME_W + 2^(PAD_R_W + M_MAG_W) < 2^(C_FRAME_W+1),
        plus sign, padded to whole 8-bit groups for the leading-one search.
    */
    localparam int FRAME_W     = 8 * (((C_FRAME_W + 2) + 7) / 8);
    localparam int N_GROUPS    = FRAME_W / 8;
    localparam int GROUP_IDX_W = $clog2(N_GROUPS);

    localparam bf16_t BF16_QNAN = 16'h7fc0;

    // Precondition -> post-condition control, delayed by the DSP latency
    typedef struct packed {
        logic              bypass;      // result = bypass_dat
        bf16_t             bypass_dat;
        logic              flip;        // bf16 input sign
        logic              x_st;        // sticky of the cut bf16 bits
        logic [BF16_E-1:0] exp_base;    // E_As + E_Ws + EXP_ADJ_CONST
    } fma_post_cond_ctrl_t;

endpackage : scale_fma_pkg


/*
    S0: E4M3 decode, bf16 accumulator alignment, bypass handling and
    DSP operands for P = C +/- (A + D) * B.
*/
module scale_fma_precond
import chief_pkg::*;
import scale_unit_pkg::*;
import scale_fma_pkg::*;
(
    // From stage SB (broadcast multiply)
    input  e4m3_bcast_t                       dsp_bcast_lane_i,
    input  chief_scaler_e4m3_t                ws_i,
    input  chief_scaler_e4m3_t                as_lane_i,
    input  logic signed [MAC_ARRAY_ACC_W-1:0] tile_acc_i,
    input  bf16_t                             bf16_acc_in_i,

    // To DSP signals
    output logic signed [DSP_AW-1:0]          dsp_a_o,
    output logic signed [DSP_BW-1:0]          dsp_b_o,
    output logic signed [DSP_DW-1:0]          dsp_d_o,
    output logic signed [DSP_CW-1:0]          dsp_cin_o,
    output logic                              dsp_mode_sub_o,

    // To post-condition (delayed by the DSP latency)
    output fma_post_cond_ctrl_t               post_cond_ctrl_o
);

`ifndef SYNTHESIS
    initial begin
        if (FRAME_W > DSP_PW)
            $fatal(1, "Frame (%0d bits) does not fit the DSP P register", FRAME_W);
        if (C_FRAME_W > DSP_CW - 1)
            $fatal(1, "Aligned X does not fit the DSP C port");
        if (PAD_R_W + MAB_W + 1 > DSP_AW || PAD_R_W + MAB_W + 1 > DSP_DW)
            $fatal(1, "Shifted scale product does not fit the A/D ports");
        if (MAC_ARRAY_ACC_W > DSP_BW)
            $fatal(1, "Tile does not fit the B port");
    end
`endif

    /* Sticky window + C port frame */
    localparam int C_SH_W = C_FRAME_W + STICKY_PAD_W;

    /*
        Scale exponents. A subnormal E4M3 scale has exponent 1, the same as
        the smallest normal: exp' = max(exp, 1).
    */
    logic [E4M3_E-1:0] as_exp, ws_exp;
    assign as_exp = as_lane_i.exp | E4M3_E'(as_lane_i.exp == '0);
    assign ws_exp = ws_i.exp      | E4M3_E'(ws_i.exp == '0);

    /*
        Special values of the product M = As * Ws * tile.
    */
    logic scale_is_nan, m_is_zero;
    assign scale_is_nan = e4m3_is_nan(ws_i) | e4m3_is_nan(as_lane_i);
    assign m_is_zero    = e4m3_is_zero(ws_i) | e4m3_is_zero(as_lane_i)
                        | (tile_acc_i == '0);

    /*
        Use effective subtraction to determine the sign of the addition.
        The tile sign stays inside M (signed B port); the bf16 sign is
        flipped back in the post-condition.
    */
    logic eff_sub;
    assign eff_sub = bf16_acc_in_i.sign ^ as_lane_i.sign ^ ws_i.sign;

    /*
        Flush to zero logic for bf16 input.

        Since lowest E4M3*E4M3 with the scale product
        >> any subnormal value in bf16.
    */
    logic bf16_acc_in_is_zero;
    assign bf16_acc_in_is_zero = (bf16_acc_in_i.exp == '0);

    logic [BF16_M:0] bf16_acc_ext;
    assign bf16_acc_ext = bf16_acc_in_is_zero ? '0 : {1'b1, bf16_acc_in_i.mant};

    /*
        Post-condition status signals:
        c_lo: bf16 value falls too small out of the adder align window
              (C = 0, the bf16 value only acts as sticky)
        c_hi: bf16 value falls too big out of the adder align window
              (product is below ulp/4: bypass the bf16 value)
        c_st: sticky bit of the bf16 bits cut below frame bit 0
    */
    logic c_lo, c_hi, c_st;
    logic [C_SH_W-1:0] shift_frame;

    /*
        Shift amount calculation logic.
    */
    always_comb begin
        logic signed [C_EXP_W-1:0] shamt_raw;
        logic        [SHAMT_W-1:0]    shamt;

        shamt_raw = $signed(C_EXP_W'(bf16_acc_in_i.exp))
                  - $signed(C_EXP_W'(as_exp))
                  - $signed(C_EXP_W'(ws_exp))
                  - $signed(C_EXP_W'(SHIFT_ADJ_CONST));

        c_hi = (shamt_raw >= C_EXP_W'(MAX_SHIFT));
        c_lo = (shamt_raw <  C_EXP_W'(MIN_SHIFT));

        /* No clamp: out of the window, C is zeroed (c_lo) or bypassed (c_hi) */
        shamt       = SHAMT_W'(shamt_raw);
        shift_frame = C_SH_W'(bf16_acc_ext) << shamt;

        /* Sticky: lower (BF16.M + 1) bits of shift_frame, or all of it */
        c_st = c_lo ? ~bf16_acc_in_is_zero : (|shift_frame[STICKY_PAD_W-1:0]);
    end

    /*
        Bypass: NaN scale, M = 0 (result = bf16 value), or M far below
        the bf16 value (c_hi).
    */
    always_comb begin
        post_cond_ctrl_o.bypass     = scale_is_nan | m_is_zero | c_hi;
        post_cond_ctrl_o.bypass_dat = bf16_acc_in_i;

        if (scale_is_nan)
            post_cond_ctrl_o.bypass_dat = BF16_QNAN;
        else if (m_is_zero && bf16_acc_in_is_zero)
            post_cond_ctrl_o.bypass_dat = '0;           // FTZ, -0 + 0 = +0
    end

    assign post_cond_ctrl_o.flip     = bf16_acc_in_i.sign;
    assign post_cond_ctrl_o.x_st     = c_st;
    assign post_cond_ctrl_o.exp_base = BF16_E'(as_exp + ws_exp + EXP_ADJ_CONST);

    assign dsp_cin_o      = c_lo ? '0 : DSP_CW'(shift_frame[C_SH_W-1 : STICKY_PAD_W]);
    assign dsp_a_o        = DSP_AW'(dsp_bcast_lane_i.prod)  << PAD_R_W;
    assign dsp_b_o        = DSP_BW'(tile_acc_i);       // signed, sign-extended
    assign dsp_d_o        = DSP_DW'(dsp_bcast_lane_i.fixup) << PAD_R_W;
    assign dsp_mode_sub_o = eff_sub;

endmodule : scale_fma_precond


/*
    DSP48E2 model: P = sub ? C - (A+D)*B : C + (A+D)*B
    AREG/BREG/CREG/DREG = 1, MREG = 1, PREG = 1  ->  latency 3.
    C and sub get one extra delay to line up with M.
*/
(* use_dsp = "yes" *)
module scale_fma_dsp
import scale_unit_pkg::*;
import scale_fma_pkg::*;
(
    input  logic                     clk_i,
    input  logic signed [DSP_AW-1:0] a_i,
    input  logic signed [DSP_BW-1:0] b_i,
    input  logic signed [DSP_DW-1:0] d_i,
    input  logic signed [DSP_CW-1:0] c_i,
    input  logic                     sub_i,
    output logic signed [DSP_PW-1:0] p_o
);
    logic signed [DSP_AW-1:0] a_q;
    logic signed [DSP_BW-1:0] b_q;
    logic signed [DSP_DW-1:0] d_q;
    logic signed [DSP_CW-1:0] c_q, c_qq;
    logic                     sub_q, sub_qq;
    logic signed [DSP_PW-1:0] m_q;

    /* Pre-adder output is DSP_AW wide in the DSP48E2. A + D < 2^(DSP_AW-1)
       here, so truncating keeps the value and lets the multiply fit one DSP. */
    logic signed [DSP_AW-1:0] ad;
    assign ad = DSP_AW'(a_q + d_q);

    always_ff @(posedge clk_i) begin
        a_q   <= a_i;
        b_q   <= b_i;
        d_q   <= d_i;
        c_q   <= c_i;
        sub_q <= sub_i;

        m_q    <= DSP_PW'(ad * b_q);
        c_qq   <= c_q;
        sub_qq <= sub_q;

        p_o <= sub_qq ? (c_qq - m_q) : (c_qq + m_q);
    end

endmodule : scale_fma_dsp


/*
    P -> bf16: leading 8-bit group, 17-bit window, fine select, RNE on the
    signed value, magnitude by ones' complement + rounding increment.
*/
module scale_fma_postcond
import chief_pkg::*;
import scale_fma_pkg::*;
(
    input  logic signed [DSP_PW-1:0] p_i,
    input  logic                     bypass_i,
    input  bf16_t                    bypass_dat_i,
    input  logic                     flip_i,
    input  logic                     x_st_i,
    input  logic [BF16_E-1:0]        exp_base_i,
    output bf16_t                    result_o
);

    logic [FRAME_W-1:0]   pf, x;
    logic             sgn;
    logic [FRAME_W+8:0]   p_ext;
    assign pf    = FRAME_W'(p_i);
    assign sgn   = pf[FRAME_W-1];

    // 1s complement of the product frame
    assign x     = pf ^ {FRAME_W{sgn}};
    assign p_ext = {sgn, pf, 8'd0};

    // Leading non-sign group, its 17-bit window, sticky of groups below
    // Note we can search for leading 1 with 1s complement because
    // the positive leading 0 will only differ in 1 position with 2s complement.
    logic [N_GROUPS-1:0]    gnz, gor;
    logic [GROUP_IDX_W-1:0] grp;
    logic [16:0]      win;
    logic             low_st;
    always_comb begin
        grp = '0;
        for (int i = 0; i < N_GROUPS; i++) begin
            gnz[i] = |x[8*i +: 8];
            gor[i] = |pf[8*i +: 8];
            if (gnz[i]) grp = GROUP_IDX_W'(i);
        end
        win    = p_ext[8*grp +: 17];               // P[8grp+8 : 8grp-8]
        low_st = 1'b0;                             // OR of groups 0 .. grp-2
        for (int i = 0; i < N_GROUPS; i++)
            if (i + 2 <= int'(grp)) low_st |= gor[i];
    end

    // Fine select inside the window
    logic [2:0]  win_shamt;    // amount to shift within the window
    logic [7:0]  top;
    logic [16:0] win_sh;
    logic [8:0]  q, m9;
    logic        g, st, rnd, p_zero;
    logic [BF16_E-1:0] fin_e;

    always_comb begin
        top = win[15:8] ^ {8{sgn}};
        win_shamt   = 3'd7;

        // leading zero detection and shift amount computation
        for (int i = 0; i < 8; i++)
            if (top[i]) win_shamt = 3'(7 - i);
        win_sh  = win << win_shamt;                            // q at [16:8], g at [7]
        q   = win_sh[16:8];
        g   = win_sh[7];
        st  = (|win_sh[6:0]) | low_st | x_st_i;
        rnd = g & (st | q[0]);

        // Fused complement and round. 
        m9  = (q ^ {9{sgn}}) + {8'd0, rnd ^ sgn};  // |q + rnd|, 128 .. 256

        // p = 8*grp + 7 - win_sh
        fin_e  = BF16_E'({grp, 3'b111} - {{GROUP_IDX_W{1'b0}}, win_shamt} + exp_base_i + m9[8]);
        p_zero = ~|gnz & ~sgn;                     // P == 0 (x_st is 0 then)
    end

    always_comb begin
        if (bypass_i)    result_o = bypass_dat_i;
        else if (p_zero) result_o = '0;                    // x - x = +0
        else             result_o = {sgn ^ flip_i, fin_e, m9[6:0]};
    end

endmodule : scale_fma_postcond


/*
    One FMA lane: precond -> DSP -> postcond -> output register.
    ctrl (reset) / data (no reset) sidebands come out aligned with result_o.
*/
module scale_fma_lane
import chief_pkg::*;
import scale_unit_pkg::*;
import scale_fma_pkg::*;
#(
    parameter  int             CTRL_W        = 1,
    parameter  int             DATA_W        = 1,
    localparam int             LATENCY       = 4
)(
    input  logic                              clk_i,
    input  logic                              rst_ni,

    input  e4m3_bcast_t                       bcast_i,
    input  chief_scaler_e4m3_t                ws_i,
    input  chief_scaler_e4m3_t                as_i,
    input  logic signed [MAC_ARRAY_ACC_W-1:0] tile_i,
    input  bf16_t                             acc_in_i,
    input  logic [CTRL_W-1:0]                 ctrl_i,
    input  logic [DATA_W-1:0]                 data_i,

    output bf16_t                             result_o,
    output logic [CTRL_W-1:0]                 ctrl_o,
    output logic [DATA_W-1:0]                 data_o
);
    localparam int DSP_LAT = 3;

    logic signed [DSP_AW-1:0] dsp_a;
    logic signed [DSP_BW-1:0] dsp_b;
    logic signed [DSP_DW-1:0] dsp_d;
    logic signed [DSP_CW-1:0] dsp_c;
    logic                     dsp_sub;
    logic signed [DSP_PW-1:0] dsp_p;

    // Post-condition control, delayed alongside the DSP
    fma_post_cond_ctrl_t side_d;
    fma_post_cond_ctrl_t side_pipe_q [0:DSP_LAT-1];

    scale_fma_precond u_pre (
        .dsp_bcast_lane_i(bcast_i),
        .ws_i            (ws_i),
        .as_lane_i       (as_i),
        .tile_acc_i      (tile_i),
        .bf16_acc_in_i   (acc_in_i),
        .dsp_a_o         (dsp_a),
        .dsp_b_o         (dsp_b),
        .dsp_d_o         (dsp_d),
        .dsp_cin_o       (dsp_c),
        .dsp_mode_sub_o  (dsp_sub),
        .post_cond_ctrl_o(side_d)
    );

    scale_fma_dsp u_dsp (
        .clk_i,
        .a_i      (dsp_a),
        .b_i      (dsp_b),
        .d_i      (dsp_d),
        .c_i      (dsp_c),
        .sub_i    (dsp_sub),
        .p_o      (dsp_p)
    );

    always_ff @(posedge clk_i) begin : side_pipe
        side_pipe_q[0] <= side_d;
        for (int s = 1; s < DSP_LAT; s++) side_pipe_q[s] <= side_pipe_q[s-1];
    end : side_pipe

    fma_post_cond_ctrl_t side_q;
    assign side_q = side_pipe_q[DSP_LAT-1];

    bf16_t result_d;

    scale_fma_postcond u_post (
        .p_i         (dsp_p),
        .bypass_i    (side_q.bypass),
        .bypass_dat_i(side_q.bypass_dat),
        .flip_i      (side_q.flip),
        .x_st_i      (side_q.x_st),
        .exp_base_i  (side_q.exp_base),
        .result_o    (result_d)
    );

    always_ff @(posedge clk_i) result_o <= result_d;

    // Sideband delay lines
    logic [CTRL_W-1:0] ctrl_pipe_q [0:LATENCY-1];
    logic [DATA_W-1:0] data_pipe_q [0:LATENCY-1];

    always_ff @(posedge clk_i) begin : ctrl_pipe
        if (!rst_ni) begin
            for (int s = 0; s < LATENCY; s++) ctrl_pipe_q[s] <= '0;
        end else begin
            ctrl_pipe_q[0] <= ctrl_i;
            for (int s = 1; s < LATENCY; s++) ctrl_pipe_q[s] <= ctrl_pipe_q[s-1];
        end
    end : ctrl_pipe

    always_ff @(posedge clk_i) begin : data_pipe
        data_pipe_q[0] <= data_i;
        for (int s = 1; s < LATENCY; s++) data_pipe_q[s] <= data_pipe_q[s-1];
    end : data_pipe

    assign ctrl_o = ctrl_pipe_q[LATENCY-1];
    assign data_o = data_pipe_q[LATENCY-1];

endmodule : scale_fma_lane
