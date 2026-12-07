`timescale 1ns / 1ps

package chief_pkg;

typedef enum int {
    FP4_MAC_ACC, 
    INT4_MAC_ACC
} chief_mac_acc_format_t;

typedef enum int  { 
    SCALE_MXE8M0, 
    SCALE_E4M3
} chief_scale_format_t; 
// fp4_scale_format_t;

typedef struct packed {
    logic sign; 
    logic [3:0] exp;
    logic [2:0] mant;
} chief_scaler_e4m3_t;

parameter int E4M3_M = 3; 
parameter int E4M3_E = 4;
// } fp4_scaler_e4m3_t;

function automatic logic e4m3_is_zero(chief_scaler_e4m3_t x);
    return x[6:0] == '0;
endfunction

function automatic logic e4m3_is_nan(chief_scaler_e4m3_t x);
    return &x[6:0];
endfunction

function automatic logic e4m3_is_subnormal(chief_scaler_e4m3_t x);
    return (x.exp == '0) && !e4m3_is_zero(x);
endfunction

typedef struct packed {
    logic sign;
    logic [1:0] exp;
    logic mant;
} fp4_e2m1_t;

typedef logic signed [3:0] int4_t;

typedef struct packed {
    /* MX format of the scaler E8M0 has no sign bits */
    logic [7:0] exp;
} chief_scaler_mxe8m0_t;

typedef union packed {
    chief_scaler_e4m3_t e4m3;
    chief_scaler_mxe8m0_t mxe8m0;
    logic [7:0] raw;
} chief_scaler_t;

// Packed structure representing standard BF16 (bfloat16)
typedef struct packed {
    logic sign; 
    logic [7:0] exp;
    logic [6:0] mant;
} bf16_t;



function automatic int IEEE_EXP_BIAS(int EXP_WIDTH);
    return (1 << (EXP_WIDTH-1)) - 1;
endfunction

parameter int BF16_E = 8;
parameter int BF16_M = 7;

parameter int MAC_ARRAY_ACC_W = 13;
parameter int MAC_ARRAY_ACC_EXP_BIAS = -2;
parameter int MAC_ARRAY_ACC_M = -MAC_ARRAY_ACC_EXP_BIAS;
    
endpackage : chief_pkg
 

