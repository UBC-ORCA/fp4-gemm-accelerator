ENTRY(_start)

/* RAM requirements differ for each dataset build
   CIFAR-10 needs 512K, MNIST needs 108 KB */
MEMORY
{
  RAM (rwx) : ORIGIN = 0x00000000, LENGTH = DEFINED(__ram_size) ? __ram_size : 108K
}

SECTIONS
{
  .text : {
    *(.text.init)
    *(.text*)
  } > RAM

  .rodata : {
    *(.rodata*)
    *(.imagedata)
  } > RAM

  .data : {
    *(.data*)
  } > RAM

  .bss (NOLOAD) : ALIGN(4) {
    *(.bss*)
    *(COMMON)
  } > RAM

  . = ALIGN(8);
  _stack_top = ORIGIN(RAM) + LENGTH(RAM);

}
