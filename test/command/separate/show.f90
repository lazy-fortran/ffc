submodule (shared_types) shared_show
contains
  module subroutine show(this)
    class(shape), intent(in) :: this
    select type (this)
    type is (square)
      print *, 'square ', this%name, this%side, this%area()
    class default
      print *, 'other ', this%name, this%area()
    end select
  end subroutine show
end submodule shared_show

block data
  integer :: parts(4)
  character(len=5) :: word
  common /settings/ parts
  common /words/ word
  data parts /7, 8, 9, 10/, word /'start'/
end block data
