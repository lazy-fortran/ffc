program change_team_names          ! other names of coarrays in change team, and teams that are none of this image
  use, intrinsic :: iso_fortran_env, only: team_type
  implicit none
  type(team_type) :: team, other
  integer :: a(2)[*], b[2:*], state
  a = [23, 32]
  b = 5
  form team (42, team)
  form team (43, other)
  change team (team, c[*] => a, d[0:*] => b)
    if (c(2)[1] /= 32 .or. d[0] /= 5) error stop 'the other names'
    if (lcobound(d, 1) /= 0) error stop 'the cobounds'
    c(1)[1] = 7
    b = 6
    if (d /= 6) error stop 'the same memory'
    state = -1
    if (c(1)[1, team_number=42, stat=state] /= 7 .or. state /= 0) error stop 'the present team'
    if (c(1)[1, team_number=-1, stat=state] /= 7 .or. state /= 0) error stop 'the initial team'
    a(2) = c(1)[1, team_number=5, stat=state]
    if (state == 0) error stop 'no team has this number'
    a(2) = c(1)[1, team=other, stat=state]
    if (state == 0) error stop 'a team that is not active'
  end team
  if (a(1) /= 7) error stop 'after the construct'
  print '(a)', 'right'
end program change_team_names
