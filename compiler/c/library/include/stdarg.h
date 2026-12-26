#ifndef STDARG_H
#define STDARG_H
typedef __builtin_va_list va_list;
#define va_start(list, last) __builtin_va_start(list, last)
#define va_arg(list, type) __builtin_va_arg(list, type)
#define va_end(list) ((void)0)
#define va_copy(to, from) ((to) = (from))
#endif
