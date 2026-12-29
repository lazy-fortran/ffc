#include <stdio.h>
void capply(int (*f)(int), int k, int *r); void twice(int x, int *r); void cmcall(void (*f)(void), int k, int *r);
static int plus_one(int i) { return i + 1; }
static void count_call(void) { printf("called\n"); }
void go(void) { int a; capply(plus_one, 5, &a); printf("%d\n", a); fflush(stdout); twice(21, &a);  printf("%d\n", a); fflush(stdout); cmcall(count_call, 7, &a); printf("%d\n", a); fflush(stdout);}
void apply_(void (*f)(int *, int *), int (*g)(int *), int *x, int *r);
static void add3(int *a, int *b) { *b = *a + 3; }
static int cube(int *a) { return *a * *a * *a; }
char previous_letter(char c);
void keep(int (*f)(int)) { int x = 5, r; apply_(add3, cube, &x, &r); printf("%d %d\n", f(10), r); fflush(stdout); }
char next_letter(char c) { return previous_letter(c + 2); }
int a_number = 42;
int is_own_address(void *f) { return f == (void *) is_own_address; }
