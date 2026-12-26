#include <stdio.h>
#define ONE 1
#define TEXT(x) #x
#define TEXT_OF(x) TEXT(x)
#define JOIN(a, b) a ## b
#define PRINT(format, ...) printf(format "\n", __VA_ARGS__)
#define EMPTY()
#define LATER TEXT EMPTY()
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define LONG \
    2
#if defined ONE && !defined(TWO) && ONE + 1 == 2 && 'a' == 97
#define CHOSEN "first"
#elif 1 / 0
#define CHOSEN "never read"
#else
#define CHOSEN "second"
#endif
#ifdef TWO
#error "is not read"
#if this is also not read
#endif
#endif
#undef ONE
int main(void) {
    int value12 = 12;
    PRINT("%s %s", TEXT( a  +  "b\n" ), TEXT_OF(LONG));
    PRINT("%d", JOIN(value, 12));
    PRINT("%d %s", MAX(MAX(1, 5), MAX(4, 3)), CHOSEN);
    PRINT("%s %s", LATER(x), TEXT_OF(ONE));
    PRINT("%d %s", __LINE__, __FILE__ + sizeof __FILE__ - 2);
#line 1000 "other.c"
    PRINT("%d %s", __LINE__, __FILE__);
    PRINT("%d", 0x10 + 010 + 'b' /* comment */ + 1); // to the end
    return sizeof "a" "bc";
}
