#ifndef SIGNAL_H
#define SIGNAL_H
typedef int sig_atomic_t;
typedef void (*__signal_action)(int);
#define SIG_DFL ((__signal_action)0)
#define SIG_IGN ((__signal_action)1)
#define SIG_ERR ((__signal_action)-1)
#define SIGHUP 1
#define SIGINT 2
#define SIGQUIT 3
#define SIGILL 4
#define SIGABRT 6
#define SIGFPE 8
#define SIGKILL 9
#define SIGSEGV 11
#define SIGPIPE 13
#define SIGTERM 15
__signal_action signal(int number, __signal_action action);
int raise(int number);
#endif
