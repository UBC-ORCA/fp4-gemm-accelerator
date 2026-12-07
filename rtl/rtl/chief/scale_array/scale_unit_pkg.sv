`timescale 1ns / 1ps

// This file contains configuration constants / custom types
// for the scale unit 

// Types local to the scale_array datapath (e4m3_scale, broadcast mul, DSP FMA).
// Kept out of chief_pkg so the global package only holds shared formats.
package scale_unit_pkg;
    import chief_pkg::*;

    // ma * Mb, where ma = Ma[E4M3_M-1:0] (row scale without its hidden bit)
    parameter int BCAST_PROD_W = 2*E4M3_M + 1;     // 7
    // Ma * Mb, full scale mantissa product (also the fixup width)
    parameter int MAB_W        = 2*(E4M3_M + 1);   // 8

    /* One lane of the shared broadcast multiply:
         Ma * Mb = prod + fixup,  fixup = h_a ? (Mb << E4M3_M) : 0
       prod -> DSP A port, fixup -> DSP D port (pre-adder).               */
    typedef struct packed {
        logic [MAB_W-1:0]        fixup;   // h_a * (Mb << E4M3_M)
        logic [BCAST_PROD_W-1:0] prod;    // ma * Mb
    } e4m3_bcast_t;


    /* 
        Pre-conditioning constant structs to condition the 
        DSP inputs
    */
    typedef struct {
        /* Product mantissa width in bits*/
        int M_WIDTH;  

        /* */
        int M_POINT_OFFSET;      

    } precond_const_cfg_t;

    // Initial DSP accumulator result bias for A & D
    // = {g, r} + padding bits for bf16.
    // NVFP4 frame layout
    parameter int M_ACCUM_SHIFT = 2 + (1 + BF16_M);
    parameter int M_WIDTH = (E4M3_M + 1) * 2 + MAC_ARRAY_ACC_W;
    parameter int M_POINT_OFFSET = 2 * E4M3_M + MAC_ARRAY_ACC_M;

    /* 2 g,r padding, 1 sign, 1 carry, M, 2 x (bf16.m + 1) 
        = 6 + M_WIDTH + 2 * (BF16_M+1) */
    parameter int RESERVED_ACC_SPACE 
        = 6 + M_WIDTH + 2 * (BF16_M+1);


    /* 
        DSP bf16 conditioning states
    */
    typedef enum {
        C_HIGH,     /* bf16 value is too large to fit in alignment window */
        C_LOW,      /* bf16 value is too small to fit in alignment window */
        C_NORMAL    
    } bf16_dsp_cond_state_t;

    parameter int DSP_AW = 27;
    parameter int DSP_BW = 18;
    parameter int DSP_CINW = 48;
    parameter int DSP_DW = 27;
    parameter int DSP_FABRIC_LSHIFT = 17;
    parameter int DSP_COUTW = 48;


    typedef struct {
        bf16_dsp_cond_state_t dsp_cond_state;
        logic bf16_sticky;

        // Zero, NaN, inf flags 
        logic M_is_zero, bf16_in_zero; 
        logic M_is_nan, bf16_in_nan;
        logic bf16_in_inf;

        // Pre-condition exponent sum 
        logic [11:0] pre_cond_exp;

    } post_cond_ctrl_t;
    
endpackage : scale_unit_pkg
