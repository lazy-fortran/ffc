! Types and bounds of arguments with any rank, and pointers to texts whose length the caller gives
program arrays_of_any_rank
  implicit none
  integer :: v(3) = [4, 5, 6]
  character(8), pointer :: name
  call show(7)
  call show(v)
  call show(reshape([1.5, 2.5], [1, 2]))
  call renew(name)
  print *, len(name), name // '|'
contains
  subroutine show(a)
    class(*), intent(in) :: a(..)
    select rank (a)
    rank (0)
      call tell('scalar', a)
    rank (1)
      print *, lbound(a), ubound(a)
      call tell('vector', a(3))
    rank (2)
      call tell('matrix', a(1, 2))
    end select
  end subroutine show
  subroutine tell(kind, x)
    character(*), intent(in) :: kind
    class(*), intent(in) :: x
    select type (x)
    type is (integer)
      print *, kind, x
    type is (real)
      print *, kind, x
    class default
      print *, kind, ' of another type'
    end select
  end subroutine tell
  subroutine renew(p)
    character(*), pointer, intent(inout) :: p
    nullify (p)
    allocate (p)
    p = 'abcdefghij'
  end subroutine renew
end program arrays_of_any_rank
