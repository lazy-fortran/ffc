/* Takes the place of the shell in the Linux layer: does what each command of system.c asks for */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>

static void pass(void)
{
  int c;
  while ((c = getchar()) != EOF) putchar(c);
}

int main(int count, char **arguments)
{
  char line[100];
  const char *command = arguments[2];
  if (!strcmp(command, "exit 7")) return 7;
  if (!strcmp(command, "kill -9 $$")) kill(getpid(), SIGKILL);
  if (!strncmp(command, "echo $GIVEN", 11)) {
    puts(getenv("GIVEN"));
    line[0] = 0;
    fgets(line, sizeof line, stdin);
    puts(line);
    return 0;
  }
  if (!strcmp(command, "cat; exit 3")) {
    pass();
    return 3;
  }
  puts("out");
  fflush(stdout);
  fputs("err\n", stderr);
  pass();
  return 0;
}
