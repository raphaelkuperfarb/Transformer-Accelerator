/******************************************************************************
* Copyright (C) 2023 Advanced Micro Devices, Inc. All Rights Reserved.
* SPDX-License-Identifier: MIT
******************************************************************************/
/*
 * helloworld.c: simple test application
 *
 * This application configures UART 16550 to baud rate 9600.
 * PS7 UART (Zynq) is not initialized by this application, since
 * bootrom/bsp configures it to baud rate 115200
 *
 * ------------------------------------------------
 * | UART TYPE   BAUD RATE                        |
 * ------------------------------------------------
 *   uartns550   9600
 *   uartlite    Configurable only in HW design
 *   ps7_uart    115200 (configured by bootrom/bsp)
 */

#include <stdio.h>
#include "platform.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xiltimer.h"
#include "platform.h"

u32 crc32_byte(u32 crc, u8 b)
{
    crc ^= b;
    for (int k = 0; k < 8; k++)
        crc = (crc >> 1) ^ (0xEDB88320U & (0U - (crc & 1)));
    return crc;
}

u8 rx_u8(void)
{
    return (u8)inbyte();
}

void tx_u8(u8 b)
{
    outbyte(b);
}

u32 rx_u32(void)
{
   u32 b0 = rx_u8();
   u32 b1 = rx_u8();
   u32 b2 = rx_u8();
   u32 b3 = rx_u8();
   return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}
void tx_u32(u32 v)
{
    outbyte(v & 0xFF);
    outbyte((v >> 8) & 0xFF);
    outbyte((v >> 16)& 0xFF);
    outbyte((v >> 24) & 0xFF);
}

void do_write(u32 addr, u32 len)
{
    u32 crc = 0xFFFFFFFF;
    for (u32 i=0; i< len; i=i+4) {
        u32 word = rx_u32();
        Xil_Out32(addr + i, word);
            
        crc = crc32_byte(crc, word & 0xFF);
        crc = crc32_byte(crc, (word >> 8) & 0xFF);
        crc = crc32_byte(crc, (word >> 16) & 0xFF);
        crc = crc32_byte(crc, (word >> 24) & 0xFF);

    }
    tx_u32(crc ^ 0xFFFFFFFF);
}
void do_read(u32 addr, u32 len)
{
    for(u32 i=0; i< len; i=i+4) {
            u32 word = Xil_In32(addr + i);
            tx_u32(word);
        }
}
#define GPIO_BASE   0xA0170000U
#define GPIO_CTRL   (GPIO_BASE + 0x0)
#define GPIO_STATUS (GPIO_BASE + 0x8)
#define DONE_BIT    0x1
#define BUSY_BIT    0x2

void do_run(u32 pc)
{
    XTime t0, t1;
    u32 status;
    u8 result;

    XTime_GetTime(&t0);
    Xil_Out32(GPIO_CTRL, (pc << 1) | 1);
    Xil_Out32(GPIO_CTRL, pc << 1);
    while (1) {
        status = Xil_In32(GPIO_STATUS);
        XTime_GetTime(&t1);
        if (status & DONE_BIT) {
            result = (status & BUSY_BIT) ? 'P' : 'D';
            break;
        }
        if (t1 - t0 > COUNTS_PER_SECOND) {
            result = 'T';
            break;
        }
    }
    XTime dt = t1 - t0;
    tx_u8(result);
    tx_u32((u32)dt);
    tx_u32((u32)(dt >> 32));
}


int main()
{
    init_platform();
    Xil_Out32(GPIO_CTRL, 0);
    xil_printf("READY %u\r\n", (u32)COUNTS_PER_SECOND);
    while(1) {
        u8 cmd = rx_u8();
        switch (cmd) {
            case 'W': {
                u32 addr = rx_u32();
                u32 len = rx_u32();
                do_write(addr, len);
                break;
            }
            case 'R': {
                u32 addr = rx_u32();
                u32 len = rx_u32();
                do_read(addr, len);
                break;  
            }
            case 'X': {
                u32 pc = rx_u32();
                do_run(pc);
                break;  
            }
            default : {
                tx_u8('?');
                break;
            }     
        }
    }
    cleanup_platform();
    return 0;
}
