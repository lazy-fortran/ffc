! Coarrays, teams, events and locks in a program with one image
program one_image
  use, intrinsic :: iso_fortran_env, only: event_type, lock_type, atomic_int_kind, atomic_logical_kind
  implicit none
  integer :: a(3)[2:4, 0:*] = 0, b[*]
  integer, codimension[5:*] :: c
  integer, allocatable :: d(:)[:]
  type(event_type) :: ready[*]
  type(lock_type) :: door[*]
  integer(atomic_int_kind) :: n[*], old
  integer :: s, k, before
  logical :: got
  allocate (d(4)[*])
  a(2) = 7
  d = 3
  a(2)[2, 0] = 8
  b = this_image()
  b[1] = b[1] + num_images()
  c = 4
  s = 9
  sync all
  sync images (*, stat=s)
  sync memory
  critical
    b = b + 1
  end critical
  call co_sum(b, stat=s)
  call co_max(a)
  print *, a, b, c[5], d(2)[1], s
  print *, this_image(a), lcobound(a), ucobound(a), lcobound(a, 2), this_image(a, 1)
  print *, image_index(a, [2, 0]), image_index(a, [3, 0]), this_image(c, 1), ucobound(c), this_image(c)
  k = 2
  print *, lcobound(a, k), ucobound(a, 1)
  call event_query(ready, before)                    ! gfortran does not begin with 0
  event post (ready)
  event post (ready[1])
  event post (ready)
  call event_query(ready, s)
  print *, s - before
  event wait (ready, until_count=2)
  call event_query(ready, s)
  print *, s - before
  event wait (ready)
  call event_query(ready, s)
  print *, s - before
  lock (door)
  unlock (door, stat=s)
  lock (door, acquired_lock=got)
  print *, got, s
  unlock (door)
  call atomic_define(n, 5)
  call atomic_add(n, 3)
  call atomic_fetch_or(n, 16, old)
  call atomic_ref(s, n)
  print *, old, s
  call atomic_cas(n, old, 24, 1)
  print *, old, n
  deallocate (d)
end program one_image
