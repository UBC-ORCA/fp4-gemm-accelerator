`timescale 1ns/1ps

/**
    Fused scale + accumulate for N_SCALE_UNITS lanes (one row group, one
    column per cycle):

        bram_acc_o[i] = RNE_bf16( bram_acc_i[i] + tile_in_i[i] * 2^TILE_INT_BIAS
                                                * as_i[i] * ws_i )

    One rounding per lane: the scale multiply and the BF16 add are done
    together in a scale_fma_lane (one DSP48E2 each, see scale_fma_lane.sv).

    Pipeline (latency 6, one token per cycle):
      S1     input capture
      S2     E4M3 decode, broadcast multiply ma_i * Mb (one shared DSP),
             fixup_i = h_a,i ? (Mb << E4M3_M) : 0
      S3-S6  scale_fma_lane: precond -> DSP (A/B/C/D, M, P) -> postcond -> reg

    The BRAM accumulator goes into the lanes at S2. The write address rides
    lane 0's data sideband; valid/end token ride its (reset) ctrl sideband.
**/
module scale_accum_array_fma
import chief_pkg::*;
import scale_unit_pkg::*;
#(
    parameter int N_SCALE_UNITS  = 4,
    parameter int TILE_INT_BIAS  = -2,
    parameter int TILE_INT_WIDTH = 16,
    parameter int COL_AW         = 3,
    parameter int ROW_AW         = 1
)
(
    input  logic clk_i,
    input  logic rst_ni,

    // Data channels
    input  chief_scaler_e4m3_t ws_i,
    input  chief_scaler_e4m3_t as_i [0:N_SCALE_UNITS-1],
    input  logic signed [TILE_INT_WIDTH-1:0]
                               tile_in_i [0:N_SCALE_UNITS-1],

    // BRAM read side (accumulator returned for the same cell)
    input  logic [COL_AW-1:0]  bram_rd_col_base_addr_i,
    input  logic [ROW_AW-1:0]  bram_rd_row_addr_i,
    input  bf16_t              bram_acc_i [0:N_SCALE_UNITS-1],
    input  logic               input_valid_i,

    // BRAM write side
    output logic               out_valid_o,
    output logic [COL_AW-1:0]  bram_wr_col_addr_o,
    output logic [ROW_AW-1:0]  bram_wr_row_addr_o,
    output bf16_t              bram_acc_o [0:N_SCALE_UNITS-1],

    // Final token of the stream
    input  logic               end_tok_i,
    output logic               end_tok_o
);

    localparam int LANE_TILE_W = MAC_ARRAY_ACC_W;

    // Sideband payloads carried through lane 0
    typedef struct packed {
        logic valid;
        logic end_tok;
    } ctrl_t;

    typedef struct packed {
        logic  [COL_AW-1:0]        col;
        logic  [ROW_AW-1:0]        row;
    } data_t;

`ifndef SYNTHESIS
    initial begin
        if (TILE_INT_BIAS != MAC_ARRAY_ACC_EXP_BIAS)
            $fatal(1, "TILE_INT_BIAS (%0d) must match the lane's MAC_ARRAY_ACC_EXP_BIAS (%0d)",
                   TILE_INT_BIAS, MAC_ARRAY_ACC_EXP_BIAS);
        if (TILE_INT_WIDTH < LANE_TILE_W)
            $fatal(1, "TILE_INT_WIDTH (%0d) is narrower than the lane tile (%0d)",
                   TILE_INT_WIDTH, LANE_TILE_W);
    end
`endif

    //------------------------------------------------------------
    // Stage 1: input capture
    //------------------------------------------------------------
    chief_scaler_e4m3_t               ws_s1;
    chief_scaler_e4m3_t               as_s1   [0:N_SCALE_UNITS-1];
    logic signed [TILE_INT_WIDTH-1:0] tile_s1 [0:N_SCALE_UNITS-1];
    bf16_t                            acc_s1  [0:N_SCALE_UNITS-1];
    ctrl_t                            ctrl_s1;
    data_t                            data_s1;

    always_ff @(posedge clk_i) begin : s1_ctrl
        if (!rst_ni) ctrl_s1 <= '0;
        else         ctrl_s1 <= '{valid: input_valid_i, end_tok: end_tok_i};
    end : s1_ctrl

    always_ff @(posedge clk_i) begin : s1_data
        ws_s1       <= ws_i;
        data_s1.col <= bram_rd_col_base_addr_i;
        data_s1.row <= bram_rd_row_addr_i;
        for (int i = 0; i < N_SCALE_UNITS; i++) begin
            as_s1[i]   <= as_i[i];
            tile_s1[i] <= tile_in_i[i];
            acc_s1[i]  <= bram_acc_i[i];
        end
    end : s1_data

`ifndef SYNTHESIS
    // The lane takes LANE_TILE_W bits: the tile must sign-extend from there
    always_ff @(posedge clk_i) begin : tile_range_check
        if (rst_ni && ctrl_s1.valid)
            for (int i = 0; i < N_SCALE_UNITS; i++)
                assert (tile_s1[i] == TILE_INT_WIDTH'(LANE_TILE_W'(tile_s1[i])))
                else $error("Tile %0d (%0d) does not fit %0d bits",
                            i, tile_s1[i], LANE_TILE_W);
    end : tile_range_check
`endif

    //------------------------------------------------------------
    // Stage 2: E4M3 decode, broadcast multiply
    //   Ma*Mb = ma*Mb + h_a * (Mb << E4M3_M),  ma = Ma[E4M3_M-1:0]
    //   Subnormal scales have no hidden bit; the lane uses exp' = max(exp, 1).
    //------------------------------------------------------------
    logic [E4M3_M:0]         ws_mant_ext;
    logic [E4M3_M:0]         as_mant_ext  [0:N_SCALE_UNITS-1];
    logic                    bcast_hidden [0:N_SCALE_UNITS-1];
    logic [BCAST_PROD_W-1:0] bcast_prod   [0:N_SCALE_UNITS-1];
    e4m3_bcast_t             bcast_s2     [0:N_SCALE_UNITS-1];

    always_comb begin : s2_decode
        ws_mant_ext = {ws_s1.exp != '0, ws_s1.mant};
        for (int i = 0; i < N_SCALE_UNITS; i++)
            as_mant_ext[i] = {as_s1[i].exp != '0, as_s1[i].mant};
    end : s2_decode

    e4m3_broadcast_mul #(
        .N_SCALE_UNITS(N_SCALE_UNITS)
    ) u_bcast (
        .row_scale_mant_ext_i     (as_mant_ext),
        .col_scale_mant_ext_i     (ws_mant_ext),
        .row_scale_mant_hidden_d_o(bcast_hidden),
        .prod_d_o                 (bcast_prod)
    );

    always_comb begin : s2_fixup
        for (int i = 0; i < N_SCALE_UNITS; i++) begin
            bcast_s2[i].prod  = bcast_prod[i];
            bcast_s2[i].fixup = bcast_hidden[i]
                                ? MAB_W'({ws_mant_ext, {E4M3_M{1'b0}}})
                                : '0;
        end
    end : s2_fixup

    // Stage 2 -> lane registers
    e4m3_bcast_t                   bcast_q [0:N_SCALE_UNITS-1];
    chief_scaler_e4m3_t            ws_q;
    chief_scaler_e4m3_t            as_q    [0:N_SCALE_UNITS-1];
    logic signed [LANE_TILE_W-1:0] tile_q  [0:N_SCALE_UNITS-1];
    bf16_t                         acc_q   [0:N_SCALE_UNITS-1];
    ctrl_t                         ctrl_s2;
    data_t                         data_s2;

    always_ff @(posedge clk_i) begin : s2_ctrl
        if (!rst_ni) ctrl_s2 <= '0;
        else         ctrl_s2 <= ctrl_s1;
    end : s2_ctrl

    always_ff @(posedge clk_i) begin : s2_data
        ws_q    <= ws_s1;
        data_s2 <= data_s1;
        for (int i = 0; i < N_SCALE_UNITS; i++) begin
            bcast_q[i] <= bcast_s2[i];
            as_q[i]    <= as_s1[i];
            tile_q[i]  <= LANE_TILE_W'(tile_s1[i]);
            acc_q[i]   <= acc_s1[i];
        end
    end : s2_data

    //------------------------------------------------------------
    // Stages 3-6: fused scale + accumulate, one lane per scale unit
    //------------------------------------------------------------
    ctrl_t ctrl_s6;
    data_t data_s6;

    for (genvar i = 0; i < N_SCALE_UNITS; i++) begin : gen_lane
        if (i == 0) begin : gen_side
            // Lane 0 carries the sidebands for all lanes (lockstep)
            scale_fma_lane #(
                .CTRL_W($bits(ctrl_t)),
                .DATA_W($bits(data_t))
            ) u_lane (
                .clk_i   (clk_i),
                .rst_ni  (rst_ni),
                .bcast_i (bcast_q[i]),
                .ws_i    (ws_q),
                .as_i    (as_q[i]),
                .tile_i  (tile_q[i]),
                .acc_in_i(acc_q[i]),
                .ctrl_i  (ctrl_s2),
                .data_i  (data_s2),
                .result_o(bram_acc_o[i]),
                .ctrl_o  (ctrl_s6),
                .data_o  (data_s6)
            );
        end else begin : gen_noside
            logic [0:0] ctrl_unused, data_unused;

            scale_fma_lane u_lane (
                .clk_i   (clk_i),
                .rst_ni  (rst_ni),
                .bcast_i (bcast_q[i]),
                .ws_i    (ws_q),
                .as_i    (as_q[i]),
                .tile_i  (tile_q[i]),
                .acc_in_i(acc_q[i]),
                .ctrl_i  (1'b0),
                .data_i  (1'b0),
                .result_o(bram_acc_o[i]),
                .ctrl_o  (ctrl_unused),
                .data_o  (data_unused)
            );
        end
    end : gen_lane

    assign out_valid_o        = ctrl_s6.valid;
    assign end_tok_o          = ctrl_s6.end_tok;
    assign bram_wr_col_addr_o = data_s6.col;
    assign bram_wr_row_addr_o = data_s6.row;

endmodule
