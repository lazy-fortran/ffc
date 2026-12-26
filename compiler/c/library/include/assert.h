#undef assert
#ifdef NDEBUG
#define assert(condition) ((void)0)
#else
void __assert_failed(const char *text, const char *file, int line);
#define assert(condition) ((condition) ? (void)0 : __assert_failed(#condition, __FILE__, __LINE__))
#endif
