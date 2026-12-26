#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int by_number(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static int by_text(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
int main(void) {
    int numbers[] = {5, -3, 9, 0, 7, -8, 2}, i, key = 7, *found;
    char *words[] = {"pear", "apple", "fig"}, buffer[100], *end, *p;
    FILE *file;
    qsort(numbers, 7, sizeof *numbers, by_number);
    qsort(words, 3, sizeof *words, by_text);
    for (i = 0; i < 7; i++) printf("%d ", numbers[i]);
    found = bsearch(&key, numbers, 7, sizeof *numbers, by_number);
    printf("%s %s %s %d\n", words[0], words[1], words[2], (int)(found - numbers));
    printf("%ld %ld %lu ", strtol(" -0x1fz", &end, 0), strtol("777", 0, 8), strtoul("4294967295", 0, 10));
    printf("%s %d\n", end, atoi("42abc"));
    errno = 0;
    printf("%ld %d\n", strtol("99999999999999999999", 0, 10), errno == ERANGE);
    p = malloc(10);
    strcpy(p, "grow");
    p = realloc(p, 100000);
    memset(p + 4, '!', 90000);
    p[90004] = 0;
    printf("%.6s %d\n", p, (int)strlen(p));
    free(p);
    p = calloc(1000, 8);
    for (i = 0; i < 8000 && !p[i]; i++) {}
    printf("%d\n", i);
    strcpy(buffer, "a,b;c");
    memmove(buffer + 1, buffer, 6);
    printf("%s %s %s %d\n", buffer, strchr(buffer, ';'), strrchr(buffer, ','), (int)strcspn(buffer, ";"));
    for (p = strtok(buffer, ",;"); p; p = strtok(0, ",;")) printf("[%s]", p);
    printf(" %d %d\n", strncmp("abcd", "abce", 3), strcmp("a", "b") < 0);
    printf("%d %d %c\n", isalpha('x') != 0, isdigit('x') != 0, toupper('x'));
    file = fopen("numbers.txt", "w");
    if (!file) return 1;
    for (i = 0; i < 3000; i++) fprintf(file, "%d\n", i * i);
    fclose(file);
    file = fopen("numbers.txt", "r+");
    fseek(file, -8, SEEK_END);
    printf("%s", fgets(buffer, 100, file));
    printf("%ld %s ", ftell(file), fgets(buffer, 100, file) ? "more" : "end");
    printf("%d\n", feof(file) != 0);
    rewind(file);
    ungetc('9', file);
    printf("%s", fgets(buffer, 100, file));
    fclose(file);
    remove("numbers.txt");
    printf("%d\n", fopen("numbers.txt", "r") == 0);
    snprintf(buffer, 6, "%d", 1234567);
    printf("%s %.6f %.6f %g\n", buffer, sqrt(2), floor(-2.5), fabs(-1.5));
    return 7;
}
