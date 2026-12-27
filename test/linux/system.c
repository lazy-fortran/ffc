/* Files, folders, processes, signals and variables. The same text as with gcc and the library of Linux */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <dirent.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <time.h>
#include <unistd.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>

static volatile sig_atomic_t received;
static void receive(int number) { received = received * 100 + number; }
static void show(const char *what, long value) { printf("%s %ld\n", what, value); }
static void fails(const char *what, long value) { printf("%s %ld, %s\n", what, value, strerror(errno)); }
static int compare(const void *a, const void *b) { return strcmp(a, b); }

static void files(void)
{
  char text[100], *line = 0, *found, names[10][20];
  size_t room = 0;
  struct stat status;
  struct dirent *entry;
  FILE *stream;
  DIR *folder;
  int number, count = 0, i;
  long total = 0;
  show("mkdir", mkdir("made", 0755));
  fails("mkdir again", mkdir("made", 0755));
  stream = fopen("made/one", "w+");
  for (i = 0; i < 3000; i++) fprintf(stream, "line %d\n", i);
  show("place", ftell(stream));
  fseek(stream, 5000, SEEK_SET);
  fgets(text, sizeof text, stream);
  printf("text %s", text);
  fseek(stream, -5, SEEK_CUR);
  fputs("####", stream);
  fflush(stream);
  show("next", getc(stream));
  ungetc('u', stream);
  show("pushed", getc(stream));
  rewind(stream);
  while (getline(&line, &room, stream) >= 0) total += strlen(line), count++;
  show("lines", count);
  show("bytes", total);
  show("end", feof(stream) != 0);
  fclose(stream);
  stream = fopen("made/one", "a");
  fputs("appended\n", stream);
  fclose(stream);
  stat("made/one", &status);
  show("size", status.st_size);
  show("file", S_ISREG(status.st_mode));
  show("mode", status.st_mode & 0777);
  number = open("made/one", O_RDWR);
  pwrite(number, "HEAD", 4, 0);
  show("pread", pread(number, text, 6, 2));
  printf("%.6s\n", text);
  show("place", lseek(number, 0, SEEK_CUR));
  show("cut", ftruncate(number, 10));
  fstat(number, &status);
  show("size", status.st_size);
  show("close", close(number));
  fails("close again", close(number));
  show("rename", rename("made/one", "made/two"));
  show("symlink", symlink("two", "made/three"));
  number = readlink("made/three", text, sizeof text);
  printf("link to %.*s\n", number, text);
  lstat("made/three", &status);
  show("link", S_ISLNK(status.st_mode));
  found = realpath("made/../made/./three", 0);
  printf("path %s\n", strstr(found, "/made/two"));
  free(found);
  folder = opendir("made");
  for (count = 0; (entry = readdir(folder)); ) strcpy(names[count++], entry->d_name);
  closedir(folder);
  qsort(names, count, sizeof names[0], compare);
  for (i = 0; i < count; i++) printf("%s\n", names[i]);
  fails("rmdir", rmdir("made"));
  show("remove", remove("made/two"));
  show("remove", remove("made/three"));
  show("remove", remove("made"));
  fails("fopen", fopen("made/one", "r") != 0);
  strcpy(text, "nameXXXXXX");
  number = mkstemp(text);
  show("temporary", number >= 0 && strcmp(text, "nameXXXXXX") != 0);
  show("access", access(text, F_OK));
  show("unlink", unlink(text));
  fails("access", access(text, F_OK));
  show("chdir", chdir("/"));
  printf("%s\n", getcwd(text, sizeof text));
}

static void processes(void)
{
  char text[200], *arguments[4];
  posix_spawn_file_actions_t actions;
  int ends[2], status, result;
  struct pollfd wait;
  struct timeval time;
  fd_set set;
  pid_t process;
  FILE *stream;
  status = system("exit 7");
  show("exit", WEXITSTATUS(status));
  status = system("kill -9 $$");
  printf("signal %d\n", WIFSIGNALED(status) ? WTERMSIG(status) : -1);
  setenv("GIVEN", "a value", 1);
  stream = popen("echo $GIVEN; read x; echo $x", "r");
  while (fgets(text, sizeof text, stream)) fputs(text, stdout);
  printf("closed %d\n", pclose(stream));
  fflush(stdout);
  stream = popen("cat; exit 3", "w");
  fputs("to the child\n", stream);
  status = pclose(stream);
  show("closed", WEXITSTATUS(status));
  arguments[0] = "sh";
  arguments[1] = "-c";
  arguments[2] = "echo out; echo err >&2; cat";
  arguments[3] = 0;
  stream = fopen("/tmp/input", "w");
  fputs("from a file\n", stream);
  fclose(stream);
  pipe(ends);
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, 0, "/tmp/input", O_RDONLY, 0);
  posix_spawn_file_actions_adddup2(&actions, ends[1], 1);
  posix_spawn_file_actions_adddup2(&actions, 1, 2);
  posix_spawn_file_actions_addclose(&actions, ends[0]);
  result = posix_spawnp(&process, "sh", &actions, 0, arguments, environ);
  posix_spawn_file_actions_destroy(&actions);
  close(ends[1]);
  show("spawn", result);
  show("wait", waitpid(process, &status, 0) == process);
  show("status", status);
  wait.fd = ends[0];
  wait.events = POLLIN;
  show("poll", poll(&wait, 1, 1000));
  show("ready", wait.revents & POLLIN);
  FD_ZERO(&set);
  FD_SET(ends[0], &set);
  time.tv_sec = 1;
  time.tv_usec = 0;
  show("select", select(ends[0] + 1, &set, 0, 0, &time));
  show("ready", FD_ISSET(ends[0], &set) != 0);
  result = read(ends[0], text, sizeof text);
  printf("%.*s", result, text);
  arguments[0] = 0;
  printf("missing: %s\n", strerror(posix_spawn(&process, "/not/there", 0, 0, arguments, environ)));
  fails("wait", waitpid(-1, 0, WNOHANG));
}

static void signals(void)
{
  struct sigaction action;
  sigset_t set, old;
  int ends[2];
  signal(SIGUSR1, receive);
  raise(SIGUSR1);
  printf("received %d", (int)received);
  sigemptyset(&set);
  sigaddset(&set, SIGUSR2);
  memset(&action, 0, sizeof action);
  action.sa_handler = receive;
  sigaction(SIGUSR2, &action, 0);
  sigprocmask(SIG_BLOCK, &set, &old);
  kill(getpid(), SIGUSR2);
  printf(" blocked %d", (int)received);
  sigprocmask(SIG_SETMASK, &old, 0);
  printf(" then %d\n", (int)received);
  signal(SIGPIPE, SIG_IGN);
  pipe(ends);
  close(ends[0]);
  fails("write", write(ends[1], "x", 1));
  fails("terminal", isatty(ends[1]));
}

static void bye(void) { printf("bye\n"); }

int main(int count, char **arguments)
{
  struct timespec time = { 0, 20000000 }, before, after;
  int i;
  for (i = 1; i < count; i++) printf("[%s]", arguments[i]);
  printf(" %s\n", getenv("NAME") ? "?" : "none");
  putenv("NAME=given");
  setenv("NAME", "new", 0);
  printf("%s ", getenv("NAME"));
  setenv("NAME", "new", 1);
  printf("%s ", getenv("NAME"));
  unsetenv("NAME");
  printf("%d\n", getenv("NAME") == 0);
  files();
  processes();
  signals();
  clock_gettime(CLOCK_MONOTONIC, &before);
  nanosleep(&time, 0);
  clock_gettime(CLOCK_MONOTONIC, &after);
  i = (after.tv_sec - before.tv_sec) * 1000 + (after.tv_nsec - before.tv_nsec) / 1000000;
  printf("slept %d since 2026 %d\n", i >= 19 && i < 2000, (long)gettimeofday((struct timeval *)&before, 0) == 0 && before.tv_sec > 1767225600);
  atexit(bye);
  fputs("without a line end ", stdout);
  return 5;
}
