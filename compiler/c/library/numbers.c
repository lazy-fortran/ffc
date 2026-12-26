/* Numbers from text and to text (N1570, 7.21.6 and 7.22.1). Real numbers are converted exactly, with all their decimal digits. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <limits.h>
#include <errno.h>
#include <math.h>
#include "files.h"

int abs(int x) { return x < 0 ? -x : x; }
long labs(long x) { return x < 0 ? -x : x; }

div_t div(int a, int b)
{
  div_t r;
  r.quot = a / b;
  r.rem = a % b;
  return r;
}

ldiv_t ldiv(long a, long b)
{
  ldiv_t r;
  r.quot = a / b;
  r.rem = a % b;
  return r;
}

static unsigned long state = 1;
void srand(unsigned seed) { state = seed; }
int rand(void) { state = state * 6364136223846793005UL + 1442695040888963407UL; return state >> 33; }

/* ------ Integers */

static int digit(int c)
{
  if (isdigit(c)) return c - '0';
  if (isalpha(c)) return tolower(c) - 'a' + 10;
  return 99;
}

static unsigned long read_integer(const char *text, char **end, int base, int *negative, int *large)
{
  const char *at = text;
  unsigned long value = 0;
  int any = 0;
  *negative = *large = 0;
  while (isspace(*at)) at++;
  if (*at == '-' || *at == '+') *negative = *at++ == '-';
  if ((base == 0 || base == 16) && at[0] == '0' && (at[1] == 'x' || at[1] == 'X') && isxdigit(at[2])) {
    at += 2;
    base = 16;
  }
  if (base == 0) base = *at == '0' ? 8 : 10;
  for (; digit(*at) < base; at++) {
    any = 1;
    if (value > (ULONG_MAX - digit(*at)) / base) *large = 1;
    value = value * base + digit(*at);
  }
  if (end) *end = (char *)(any ? at : text);
  return value;
}

long strtol(const char *text, char **end, int base)
{
  int negative, large;
  unsigned long value = read_integer(text, end, base, &negative, &large);
  if (large || value > (unsigned long)LONG_MAX + negative) {
    errno = ERANGE;
    return negative ? LONG_MIN : LONG_MAX;
  }
  return negative ? -value : value;
}

unsigned long strtoul(const char *text, char **end, int base)
{
  int negative, large;
  unsigned long value = read_integer(text, end, base, &negative, &large);
  if (large) {
    errno = ERANGE;
    return ULONG_MAX;
  }
  return negative ? -value : value;
}

long long strtoll(const char *text, char **end, int base) { return strtol(text, end, base); }
unsigned long long strtoull(const char *text, char **end, int base) { return strtoul(text, end, base); }
int atoi(const char *text) { return strtol(text, 0, 10); }
long atol(const char *text) { return strtol(text, 0, 10); }
double atof(const char *text) { return strtod(text, 0); }

/* ------ Real numbers as decimal digits: 0.d1 d2 d3 ... * 10^point */

#define MOST_DIGITS 1200
struct decimal {
  int count, point;
  char digit[MOST_DIGITS + 1];
};

static void trim(struct decimal *d)
{
  int zeros = 0;
  while (d->count > 0 && d->digit[d->count - 1] == 0) d->count--;
  while (zeros < d->count && d->digit[zeros] == 0) zeros++;
  if (zeros) {
    memmove(d->digit, d->digit + zeros, d->count - zeros);
    d->count -= zeros;
    d->point -= zeros;
  }
}

static void multiply(struct decimal *d, int factor)        /* at most 2^20 */
{
  long carry = 0;
  int i, new = 0;
  char front[12];
  for (i = d->count - 1; i >= 0; i--) {
    carry += (long)d->digit[i] * factor;
    d->digit[i] = carry % 10;
    carry /= 10;
  }
  for (; carry; carry /= 10) front[new++] = carry % 10;
  if (d->count + new > MOST_DIGITS) d->count = MOST_DIGITS - new;
  memmove(d->digit + new, d->digit, d->count);
  for (i = 0; i < new; i++) d->digit[i] = front[new - 1 - i];
  d->count += new;
  d->point += new;
  trim(d);
}

static void divide(struct decimal *d, int divisor)
{
  long rest = 0;
  int i;
  for (i = 0; i < d->count; i++) {
    rest = 10 * rest + d->digit[i];
    d->digit[i] = rest / divisor;
    rest %= divisor;
  }
  while (rest && d->count < MOST_DIGITS) {
    rest *= 10;
    d->digit[d->count++] = rest / divisor;
    rest %= divisor;
  }
  trim(d);
}

static void scale(struct decimal *d, int power)            /* times 2^power */
{
  for (; power >= 20; power -= 20) multiply(d, 1 << 20);
  if (power > 0) multiply(d, 1 << power);
  for (; power <= -20; power += 20) divide(d, 1 << 20);
  if (power < 0) divide(d, 1 << -power);
}

static void round_digits(struct decimal *d, int count)     /* to the nearest, in the middle to the even digit */
{
  int up;
  if (count >= d->count) return;
  if (count < 0) {
    d->count = 0;
    return;
  }
  up = d->digit[count] > 5 || (d->digit[count] == 5 && (d->count > count + 1 || (count > 0 && d->digit[count - 1] % 2)));
  d->count = count;
  if (up) {
    while (count > 0 && d->digit[count - 1] == 9) count--;
    d->count = count;
    if (count) d->digit[count - 1]++;
    else {
      d->digit[0] = 1;
      d->count = 1;
      d->point++;
    }
  }
  trim(d);
}

union real {
  double value;
  unsigned long bits;
};

static void to_decimal(double x, struct decimal *d)
{
  union real r;
  long fraction;
  int exponent, i;
  r.value = x;
  exponent = r.bits >> 52 & 2047;
  fraction = r.bits & ((1L << 52) - 1);
  if (exponent) fraction |= 1L << 52; else exponent = 1;
  for (i = 19; i >= 0; i--) {
    d->digit[i] = fraction % 10;
    fraction /= 10;
  }
  d->count = d->point = 20;
  trim(d);
  scale(d, exponent - 1075);
}

static double from_decimal(struct decimal *d)
{
  union real r;
  long fraction = 0;
  int exponent = 1075, i, step;
  r.bits = 0;
  if (d->count == 0 || d->point < -330) return 0;
  if (d->point > 310) return HUGE_VAL;
  while (d->point > 16) {                                  /* until it is below 2^53 */
    step = d->point > 24 ? 20 : 1;
    if (step == 1 && d->point == 16) break;
    scale(d, -step);
    exponent += step;
  }
  for (;;) {
    fraction = 0;
    for (i = 0; i < d->point; i++) fraction = 10 * fraction + (i < d->count ? d->digit[i] : 0);
    if (fraction >= 1L << 53) scale(d, -1), exponent++;
    else if (fraction < 1L << 52 && exponent > 1) {
      step = fraction < 1L << 30 && exponent > 21 ? 20 : 1;
      scale(d, step);
      exponent -= step;
    } else if (exponent < 1) scale(d, -1), exponent++;
    else break;
  }
  if (d->point >= 0) round_digits(d, d->point);
  else d->count = 0;
  fraction = 0;
  for (i = 0; i < d->point; i++) fraction = 10 * fraction + (i < d->count ? d->digit[i] : 0);
  if (fraction == 1L << 53) fraction >>= 1, exponent++;
  if (exponent >= 2047) return HUGE_VAL;
  r.bits = fraction & (1L << 52) ? ((unsigned long)exponent << 52) + (fraction - (1L << 52)) : fraction;
  return r.value;
}

static int word(const char *text, const char *wanted)      /* without regard to capitals */
{
  int n = 0;
  for (; wanted[n]; n++) if (tolower(text[n]) != wanted[n]) return 0;
  return n;
}

double strtod(const char *text, char **end)
{
  static struct decimal d;
  const char *at = text;
  char *behind;
  int negative = 0, any = 0, point = 0;
  long power;
  double value;
  if (end) *end = (char *)text;
  while (isspace(*at)) at++;
  if (*at == '-' || *at == '+') negative = *at++ == '-';
  if (word(at, "inf") || word(at, "nan")) {
    value = HUGE_VAL;
    if (word(at, "nan")) value = value - value;
    at += word(at, "infinity") ? 8 : 3;
  } else if (at[0] == '0' && (at[1] == 'x' || at[1] == 'X')) {
    unsigned long whole = 0;
    power = 0;
    for (at += 2; isxdigit(*at) || (*at == '.' && !point); at++) {
      if (*at == '.') {
        point = 1;
        continue;
      }
      if (whole >> 60) {
        if (digit(*at)) whole |= 1;
        if (!point) power += 4;
      } else {
        whole = 16 * whole + digit(*at);
        if (point) power -= 4;
      }
    }
    if (*at == 'p' || *at == 'P') {
      power += strtol(at + 1, &behind, 10);
      if (behind > at + 1) at = behind;
    }
    value = ldexp((double)whole, power);
  } else {
    d.count = d.point = 0;
    for (; isdigit(*at) || (*at == '.' && !point); at++) {
      if (*at == '.') {
        point = 1;
        continue;
      }
      any = 1;
      if (d.count == 0 && *at == '0') {
        if (point) d.point--;
        continue;
      }
      if (d.count < MOST_DIGITS - 40) d.digit[d.count++] = *at - '0';
      else if (*at != '0') d.digit[d.count - 1] |= 1;
      if (!point) d.point++;
    }
    if (!any) return 0;
    if (*at == 'e' || *at == 'E') {
      power = strtol(at + 1, &behind, 10);
      if (behind > at + 1 && isdigit(behind[-1])) {
        at = behind;
        if (power > 100000) power = 100000;
        if (power < -100000) power = -100000;
        d.point += power;
      }
    }
    trim(&d);
    value = from_decimal(&d);
    if (value > 1.7976931348623157e308) errno = ERANGE;
  }
  if (end) *end = (char *)at;
  return negative ? -value : value;
}

/* ------ printf. The parts of the text go to a stream or to memory */

struct target {
  FILE *stream;
  char *to;
  size_t room, count;
};

static void put_part(struct target *t, const char *bytes, long count)
{
  if (count <= 0) return;
  if (t->stream) __put(t->stream, bytes, count);
  else if (t->count < t->room) memcpy(t->to + t->count, bytes, t->count + count <= t->room ? count : t->room - t->count);
  t->count += count;
}

static void put_many(struct target *t, char c, long count)
{
  for (; count > 0; count--) put_part(t, &c, 1);
}

static char *exponent_text(char *out, int exponent, char letter)
{
  *out++ = letter;
  *out++ = exponent < 0 ? '-' : '+';
  exponent = abs(exponent);
  if (exponent >= 100) *out++ = '0' + exponent / 100;
  *out++ = '0' + exponent / 10 % 10;
  *out++ = '0' + exponent % 10;
  return out;
}

static char *real_text(char *out, double x, char way, int precision, int full)
{
  static struct decimal d;
  int i, exponent, last;
  char small = tolower(way);
  to_decimal(x, &d);
  if (small == 'f') round_digits(&d, d.point + precision);
  else if (small == 'e') round_digits(&d, precision + 1);
  else {
    if (precision == 0) precision = 1;
    round_digits(&d, precision);
  }
  exponent = d.count ? d.point - 1 : 0;
  if (small == 'g') {
    small = exponent < -4 || exponent >= precision ? 'e' : 'f';
    last = full ? precision : d.count ? d.count : 1;
    precision = small == 'e' ? last - 1 : last - 1 - exponent;
    if (precision < 0) precision = 0;
  }
#define DIGIT(i) ((i) >= 0 && (i) < d.count ? '0' + d.digit[i] : '0')
  if (small == 'e') {
    *out++ = DIGIT(0);
    if (precision || full) *out++ = '.';
    for (i = 1; i <= precision; i++) *out++ = DIGIT(i);
    return exponent_text(out, exponent, isupper(way) ? 'E' : 'e');
  }
  if (d.count == 0) d.point = 0;
  if (d.point <= 0) *out++ = '0';
  for (i = 0; i < d.point; i++) *out++ = DIGIT(i);
  if (precision || full) *out++ = '.';
  for (i = d.point; i < d.point + precision; i++) *out++ = DIGIT(i);
  return out;
}

static char *hexadecimal_real(char *out, double x, int upper, int precision)
{
  const char *digits = upper ? "0123456789ABCDEFX" : "0123456789abcdefx";
  union real r;
  unsigned long fraction;
  int exponent, shift = 48;
  r.value = x;
  exponent = r.bits >> 52 & 2047;
  fraction = r.bits & ((1L << 52) - 1);
  if (exponent) fraction |= 1L << 52;
  else exponent = fraction ? 1 : 1023;
  if (precision >= 0 && precision < 13) {
    unsigned long unit = 1UL << (52 - 4 * precision), rest = fraction % unit;
    fraction -= rest;
    if (rest > unit / 2 || (rest == unit / 2 && fraction & unit)) fraction += unit;
  }
  *out++ = '0';
  *out++ = digits[16];
  *out++ = digits[fraction >> 52];
  fraction &= (1L << 52) - 1;
  if (precision > 0 || (precision < 0 && fraction)) *out++ = '.';
  for (; precision > 0 || (precision < 0 && fraction); precision--, shift -= 4) {
    *out++ = shift >= 0 ? digits[fraction >> shift & 15] : '0';
    if (shift >= 0) fraction &= (1L << shift) - 1;
  }
  out = exponent_text(out, exponent - 1023, upper ? 'P' : 'p');
  if (abs(exponent - 1023) < 10) {               /* this exponent has no zero in front */
    out[-2] = out[-1];
    out--;
  }
  return out;
}

static void format_text(struct target *t, const char *format, va_list list)
{
  static char room[6000];
  const char *begin, *text;
  char sign, *end, way;
  int left, zero, plus, blank, full, width, precision, size, base, prefix;
  long length, zeros, pad;
  unsigned long n;
  for (;;) {
    for (begin = format; *format && *format != '%'; format++) ;
    put_part(t, begin, format - begin);
    if (!*format++) return;
    left = zero = plus = blank = full = 0;
    for (; ; format++) {
      if (*format == '-') left = 1;
      else if (*format == '0') zero = 1;
      else if (*format == '+') plus = 1;
      else if (*format == ' ') blank = 1;
      else if (*format == '#') full = 1;
      else break;
    }
    width = 0;
    if (*format == '*') {
      format++;
      width = va_arg(list, int);
      if (width < 0) left = 1, width = -width;
    } else while (isdigit(*format)) width = 10 * width + *format++ - '0';
    precision = -1;
    if (*format == '.') {
      format++;
      precision = 0;
      if (*format == '*') {
        format++;
        precision = va_arg(list, int);
      } else while (isdigit(*format)) precision = 10 * precision + *format++ - '0';
    }
    size = 4;
    for (; ; format++) {
      if (*format == 'h') size /= 2;
      else if (*format == 'l' || *format == 'z' || *format == 't' || *format == 'j') size = 8;
      else if (*format != 'L') break;
    }
    way = *format++;
    text = room;
    length = zeros = prefix = 0;
    sign = 0;
    switch (way) {
    case 'd': case 'i':
      n = size == 8 ? va_arg(list, long) : va_arg(list, int);
      if (size == 2) n = (short)n;
      if (size == 1) n = (signed char)n;
      if ((long)n < 0) sign = '-', n = -n;
      else if (plus) sign = '+';
      else if (blank) sign = ' ';
      base = 10;
      goto integer;
    case 'p':
      full = 1;
      size = 8;
      /* fall through */
    case 'u': case 'x': case 'X': case 'o':
      n = size == 8 ? va_arg(list, unsigned long) : va_arg(list, unsigned);
      if (size == 2) n = (unsigned short)n;
      if (size == 1) n = (unsigned char)n;
      base = way == 'u' ? 10 : way == 'o' ? 8 : 16;
      if (full && base == 16 && n) prefix = way == 'X' ? 'X' : 'x';
    integer:
      end = room + 80;
      for (; n; n /= base) *--end = (way == 'X' ? "0123456789ABCDEF" : "0123456789abcdef")[n % base];
      length = room + 80 - end;
      text = end;
      if (precision < 0) zeros = length == 0;
      else {
        zero = 0;
        if (precision > length) zeros = precision - length;
      }
      if (full && base == 8 && zeros == 0) zeros = 1;
      break;
    case 'c':
      room[0] = va_arg(list, int);
      length = 1;
      zero = 0;
      break;
    case 's':
      text = va_arg(list, char *);
      if (!text) text = "(null)";
      while ((precision < 0 || length < precision) && text[length]) length++;
      zero = 0;
      break;
    case 'e': case 'E': case 'f': case 'F': case 'g': case 'G': case 'a': case 'A': {
      union real r;
      r.value = va_arg(list, double);
      if (r.bits >> 63) sign = '-', r.bits &= ~0UL >> 1;
      else if (plus) sign = '+';
      else if (blank) sign = ' ';
      if ((r.bits >> 52) == 2047) {
        text = r.bits << 12 ? (isupper(way) ? "NAN" : "nan") : isupper(way) ? "INF" : "inf";
        length = 3;
        zero = 0;
        break;
      }
      if (way == 'a' || way == 'A') end = hexadecimal_real(room, r.value, way == 'A', precision);
      else end = real_text(room, r.value, way, precision < 0 ? 6 : precision > 4000 ? 4000 : precision, full);
      length = end - room;
      break;
    }
    case 'n':
      *va_arg(list, int *) = t->count;
      continue;
    case '%':
      put_part(t, "%", 1);
      continue;
    default:
      put_part(t, format - 2, 2);
      continue;
    }
    pad = width - length - zeros - (sign != 0) - 2 * (prefix != 0);
    if (zero && !left && pad > 0) zeros += pad, pad = 0;
    if (!left) put_many(t, ' ', pad);
    if (sign) put_part(t, &sign, 1);
    if (prefix) put_part(t, prefix == 'x' ? "0x" : "0X", 2);
    put_many(t, '0', zeros);
    put_part(t, text, length);
    if (left) put_many(t, ' ', pad);
  }
}

int vfprintf(FILE *stream, const char *format, va_list list)
{
  struct target t = { stream };
  format_text(&t, format, list);
  return t.count;
}

int vsnprintf(char *to, size_t room, const char *format, va_list list)
{
  struct target t = { 0, to };
  if (room) t.room = room - 1;
  format_text(&t, format, list);
  if (room) to[t.count < t.room ? t.count : t.room] = 0;
  return t.count;
}

int vprintf(const char *format, va_list list) { return vfprintf(stdout, format, list); }
int vsprintf(char *to, const char *format, va_list list) { return vsnprintf(to, INT_MAX, format, list); }

int printf(const char *format, ...)
{
  va_list list;
  va_start(list, format);
  return vfprintf(stdout, format, list);
}

int fprintf(FILE *stream, const char *format, ...)
{
  va_list list;
  va_start(list, format);
  return vfprintf(stream, format, list);
}

int sprintf(char *to, const char *format, ...)
{
  va_list list;
  va_start(list, format);
  return vsnprintf(to, INT_MAX, format, list);
}

int snprintf(char *to, size_t room, const char *format, ...)
{
  va_list list;
  va_start(list, format);
  return vsnprintf(to, room, format, list);
}

/* ------ scanf */

int sscanf(const char *text, const char *format, ...)
{
  va_list list;
  const char *start = text;
  int found = 0, width, size, keep;
  va_start(list, format);
  for (; *format; format++) {
    if (isspace(*format)) {
      while (isspace(*text)) text++;
      continue;
    }
    if (*format != '%') {
      if (*text != *format) return found;
      text++;
      continue;
    }
    format++;
    keep = 1;
    width = 0;
    size = 4;
    if (*format == '*') keep = 0, format++;
    while (isdigit(*format)) width = 10 * width + *format++ - '0';
    if (width == 0) width = INT_MAX;
    for (; ; format++) {
      if (*format == 'h') size /= 2;
      else if (*format == 'l' || *format == 'z') size = 8;
      else break;
    }
    if (*format != 'c' && *format != '[' && *format != 'n') while (isspace(*text)) text++;
    if (*format == 'n') {
      *va_arg(list, int *) = text - start;
      continue;
    }
    if (!*text) return found ? found : EOF;
    if (*format == 's' || *format == 'c' || *format == '[') {
      char *to = keep ? va_arg(list, char *) : 0, set[256];
      int count = 0, wanted = 1, i, single = *format == 'c';
      if (single && width == INT_MAX) width = 1;
      if (*format == '[') {
        memset(set, 0, 256);
        if (*++format == '^') wanted = 0, format++;
        do {
          if (format[1] == '-' && format[2] && format[2] != ']') {
            for (i = *format & 255; i <= (format[2] & 255); i++) set[i] = 1;
            format += 2;
          } else set[*format & 255] = 1;
        } while (*++format && *format != ']');
      } else for (i = 0; i < 256; i++) set[i] = single || !isspace(i);
      for (; count < width && *text && set[*text & 255] == wanted; count++, text++) if (keep) to[count] = *text;
      if (count == 0) return found;
      if (keep && !single) to[count] = 0;
    } else {
      char part[400], *end;
      int n = 0;
      while (n < width && n < 399 && text[n]) part[n] = text[n], n++;
      part[n] = 0;
      if (strchr("eEfgG", *format)) {
        double value = strtod(part, &end);
        if (end == part) return found;
        if (keep && size == 8) *va_arg(list, double *) = value;
        else if (keep) *va_arg(list, float *) = value;
      } else {
        long value = strtol(part, &end, *format == 'i' ? 0 : *format == 'o' ? 8 : strchr("xXp", *format) ? 16 : 10);
        if (end == part) return found;
        if (*format == 'p') size = 8;
        if (keep) {
          void *to = va_arg(list, void *);
          if (size == 8) *(long *)to = value;
          else if (size == 4) *(int *)to = value;
          else if (size == 2) *(short *)to = value;
          else *(char *)to = value;
        }
      }
      text += end - part;
    }
    found += keep;
  }
  return found;
}
