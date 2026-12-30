#include <stdio.h>
#include <stddef.h>
#include <ISO_Fortran_binding.h>
void show(CFI_cdesc_t *a) { printf("%d %d %d %d", (int)a->elem_len, a->rank, a->attribute, a->type);
  for (int i = 0; i < a->rank; i++) printf(" (%d %d %d)", (int)a->dim[i].lower_bound, (int)a->dim[i].extent, (int)a->dim[i].sm);
  printf("\n"); fflush(stdout); }
void shape2(CFI_cdesc_t *a, int n) { if (a) show(a); else printf("none %d\n", n); fflush(stdout); }
void text(CFI_cdesc_t *s, CFI_cdesc_t *t) { show(s); printf("%.*s\n", (int)s->elem_len, (char*)s->base_addr); if (t) show(t); fflush(stdout); }
void alloc(CFI_cdesc_t *a) { show(a); }
void texts(CFI_cdesc_t *t, int n) { show(t); printf("%.*s %d\n", (int)t->elem_len*n, (char *)t->base_addr, n); fflush(stdout); }
void tight(CFI_cdesc_t *a, CFI_cdesc_t *b, CFI_cdesc_t *t, int n);
void from_c(CFI_cdesc_t *s, CFI_cdesc_t *a);
void back(void) { CFI_CDESC_T(0) s; CFI_CDESC_T(1) a; int v[6] = {1,2,3,4,5,6}; char *w = "from c";
  s.base_addr = w; s.elem_len = 6; s.rank = 0; s.version = 1; s.attribute = 2; s.type = CFI_type_char;
  a.base_addr = v; a.elem_len = 4; a.rank = 1; a.version = 1; a.attribute = 2; a.type = CFI_type_int;
  a.dim[0].lower_bound = 0; a.dim[0].extent = 3; a.dim[0].sm = 8;
  from_c((CFI_cdesc_t*)&s, (CFI_cdesc_t*)&a);
  printf("%d %d %d\n", v[0], v[1], v[2]);
  CFI_CDESC_T(1) t; char words[] = "abc-def-ghi-";
  t.base_addr = words; t.elem_len = 3; t.rank = 1; t.version = 1; t.attribute = 2; t.type = CFI_type_char;
  t.dim[0].lower_bound = 0; t.dim[0].extent = 3; t.dim[0].sm = 4;
  tight((CFI_cdesc_t*)&a, NULL, (CFI_cdesc_t*)&t, 3); tight((CFI_cdesc_t*)&a, (CFI_cdesc_t*)&a, (CFI_cdesc_t*)&t, 3);
  printf("%d %d %d %d %d %d %s\n", v[0], v[1], v[2], v[3], v[4], v[5], words); fflush(stdout);
  CFI_CDESC_T(2) m, part; CFI_cdesc_t *d = (CFI_cdesc_t *)&m, *e = (CFI_cdesc_t *)&part;
  CFI_index_t first[2] = {2, -1}, last[2] = {4, 5}, step[2] = {2, 3}, place[2] = {4, 2}, extent[2] = {2, 3};
  printf("%d", CFI_establish(d, NULL, CFI_attribute_allocatable, CFI_type_double, 0, 2, NULL));
  printf(" %d", CFI_allocate(d, first, last, 0)); printf(" %d", CFI_is_contiguous(d));
  printf(" %d", (int)((char *)CFI_address(d, place) - (char *)d->base_addr)); show(d);
  printf("%d", CFI_establish(e, NULL, CFI_attribute_other, CFI_type_double, 0, 2, extent));
  printf(" %d", CFI_section(e, d, NULL, NULL, step)); printf(" %d", CFI_is_contiguous(e)); show(e);
  printf("%d", CFI_deallocate(d)); printf(" %d\n", d->base_addr == NULL);
  printf("length 0: %d", CFI_establish(e, NULL, CFI_attribute_allocatable, CFI_type_char, 0, 0, NULL));
  printf(" %d", CFI_allocate(e, NULL, NULL, 4)); printf(" %d", (int)e->elem_len); printf(" %d\n", CFI_deallocate(e));
  struct {int i; double x;} pairs[3]; CFI_CDESC_T(1) all, some; CFI_index_t three[1] = {3}, low[1] = {7};
  CFI_establish((CFI_cdesc_t *)&all, pairs, CFI_attribute_other, CFI_type_struct, sizeof pairs[0], 1, three);
  CFI_establish((CFI_cdesc_t *)&some, NULL, CFI_attribute_pointer, CFI_type_double, 0, 1, three);
  printf("part %d", CFI_select_part((CFI_cdesc_t *)&some, (CFI_cdesc_t *)&all, 8, 0)); show((CFI_cdesc_t *)&some);
  printf("pointer %d", CFI_setpointer((CFI_cdesc_t *)&some, (CFI_cdesc_t *)&some, low)); show((CFI_cdesc_t *)&some); }
