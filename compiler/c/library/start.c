/* Begin and end of a program. */
#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <locale.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include "files.h"

int main(int count, char **arguments);
int errno;

#define MOST_ARGUMENTS 4000
static char *arguments[MOST_ARGUMENTS + 1];
static void (*exit_actions[32])(void);
static int exit_count;

void _ffc_start(void)
{
  int count = __read_files(arguments, MOST_ARGUMENTS);
  exit(main(count, arguments));
}

int atexit(void (*action)(void))
{
  if (exit_count == 32) return -1;
  exit_actions[exit_count++] = action;
  return 0;
}

void _exit(int status)
{
  __write_files();
  _ffc_stop_program(status & 255);
}

void exit(int status)
{
  while (exit_count > 0) exit_actions[--exit_count]();
  _exit(status);
}

void abort(void)
{
  fputs("abort\n", stderr);
  _exit(134);
}

void __assert_failed(const char *text, const char *file, int line)
{
  fprintf(stderr, "%s:%d: assertion failed: %s\n", file, line, text);
  _exit(134);
}

/* What a program without an operating system around it finds: no variables, no signals, no clock */
char *getenv(const char *name) { return 0; }
int system(const char *command) { return -1; }
__signal_action signal(int number, __signal_action action) { return SIG_DFL; }
int raise(int number) { _exit(128 + number); return 0; }
pid_t getpid(void) { return 1; }
int isatty(int number) { return 0; }

time_t time(time_t *place)
{
  if (place) *place = 0;
  return 0;
}

clock_t clock(void) { return 0; }

struct tm *gmtime(const time_t *time)
{
  static struct tm result;
  long days = *time / 86400, rest = *time % 86400, year = 1970, month = 0, length;
  static const int lengths[12] = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
  if (rest < 0) rest += 86400, days--;
  result.tm_hour = rest / 3600;
  result.tm_min = rest / 60 % 60;
  result.tm_sec = rest % 60;
  result.tm_wday = ((days + 4) % 7 + 7) % 7;
#define LEAP(y) ((y) % 4 == 0 && ((y) % 100 != 0 || (y) % 400 == 0))
  while (days < 0) days += 365 + LEAP(--year);
  while (days >= 365 + LEAP(year)) days -= 365 + LEAP(year), year++;
  result.tm_year = year - 1900;
  result.tm_yday = days;
  for (; days >= (length = lengths[month] + (month == 1 && LEAP(year))); month++) days -= length;
  result.tm_mon = month;
  result.tm_mday = days + 1;
  return &result;
}

struct tm *localtime(const time_t *time) { return gmtime(time); }

char *ctime(const time_t *time)
{
  static char text[40];
  struct tm *t = gmtime(time);
  sprintf(text, "%.3s %.3s %2d %.2d:%.2d:%.2d %d\n", &"SunMonTueWedThuFriSat"[3 * t->tm_wday],
          &"JanFebMarAprMayJunJulAugSepOctNovDec"[3 * t->tm_mon], t->tm_mday, t->tm_hour, t->tm_min, t->tm_sec, 1900 + t->tm_year);
  return text;
}

char *setlocale(int category, const char *name) { return "C"; }

struct lconv *localeconv(void)
{
  static struct lconv result = { "." };
  return &result;
}
