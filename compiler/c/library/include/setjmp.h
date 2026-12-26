#ifndef SETJMP_H
#define SETJMP_H
typedef long jmp_buf[3];
int _ffc_save_place(long *place);
void _ffc_restore_place(long *place, long value);
#define setjmp(place) _ffc_save_place(place)
#define longjmp(place, value) _ffc_restore_place(place, (value) ? (value) : 1)
#endif
