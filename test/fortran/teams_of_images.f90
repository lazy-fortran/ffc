! Bounds of the images of allocated coarrays, and teams
program teams
  use, intrinsic :: iso_fortran_env, only: team_type
  implicit none
  integer, allocatable :: a(:)[:, :], b[:], c(:)[:, :]
  type(team_type) :: team
  integer :: s
  allocate (a(3)[2:4, 0:*], b[-1:*])
  a = 5
  print *, lcobound(a), ucobound(a), lcobound(b), ucobound(b), this_image(a), coshape(a)
  call move_alloc(a, c)
  print *, allocated(a), lcobound(c), ucobound(c), c
  form team (7, team, stat=s)
  print *, s, team_number()
  change team (team)
    allocate (a(2)[1:1, *])
    print *, team_number(), this_image(), num_images(), allocated(a)
  end team
  print *, team_number(), allocated(a)
end program teams
